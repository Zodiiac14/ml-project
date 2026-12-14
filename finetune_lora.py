#!/usr/bin/env python3
"""Step 3: fine-tune QueryLM with LoRA so that it decides by itself when to search.

Training data = the labelling run (labels/*.jsonl from label_with_model.py) joined with the questions and gold
answers (data/*.jsonl from collect_datasets.py). Every question becomes one text in QueryLM's own format
(zero-shot: no few-shot examples in front):

  needs search:  Question: {q}\\n<WEB_QUERY>{query}</WEB_QUERY> <WEB_RESPONSE>{passage}</WEB_RESPONSE>\\nAnswer: {gold}<eos>
  no search:     Question: {q}\\nAnswer: {gold}<eos>

The loss is only on what the model must produce itself: the first token after the question (the decision:
<WEB_QUERY> or "Answer"; weighted x10 by default, since one token would otherwise drown among the answer
tokens), the query, and the answer. The question and the passage are context only, as in QueryLM's
pretraining (passages carried no loss). Query and passage are the ones the labelling run produced.

Which questions are "needs search" (--label-source):
  dataset   by dataset (collect_datasets.py): PopQA/NQ/TriviaQA -> search, GSM8K/Dolly/SmolTalk -> no search
  model     by QueryLM's own answers: label 1 -> search, 0 -> no search; unlabelled questions ("wrong both
            ways") are skipped (--unlabeled), and search examples are oversampled (--min-search-frac)

LoRA = small low-rank adapters added to every linear layer inside the transformer blocks; QueryLM's own weights
stay frozen. It is implemented here directly (no peft), because QueryLM runs its own model code; the script
checks that the adapters really change the model's output before it trains.

Commands:
  check   attach LoRA, verify it works, train a few steps on the pilot labels (a few-minute smoke test)
  train   train, save the adapter to <out-dir>/adapter.pt, then evaluate on the test split
  eval    evaluate a saved adapter: decision quality, and answer accuracy vs. how often it searches

Usage (on a GPU, from the folder with label_with_model.py):
  python finetune_lora.py check --labels-dir labels_pilot
  python finetune_lora.py train --label-source dataset            # -> lora_dataset/
  python finetune_lora.py train --label-source model              # -> lora_model/
  python finetune_lora.py eval  --adapter lora_dataset
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from label_with_model import (
    ANSWER_CUE,
    ANSWER_MAX_NEW,
    MODEL_NAME,
    Q_CLOSE,
    Q_OPEN,
    R_CLOSE,
    R_OPEN,
    QueryLM,
    clean_text,
    format_question,
    gold_text,
    grade,
    grading_mode,
    make_batches,
    pick_device_dtype,
    read_jsonl,
    run_batched,
)

# --------------------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------------------


class LoRALinear(torch.nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T.  base is frozen; B starts at zero, so training starts from the
    unchanged model. A and B are kept in float32 and used in the activations' dtype."""

    def __init__(self, base, in_features, out_features, rank, alpha, dropout):
        super().__init__()
        self.base, self.in_features, self.out_features = base, in_features, out_features
        self.scale = alpha / rank
        dev = base.weight.device
        self.lora_A = torch.nn.Parameter(torch.empty(rank, in_features, device=dev, dtype=torch.float32))
        self.lora_B = torch.nn.Parameter(torch.zeros(out_features, rank, device=dev, dtype=torch.float32))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity()
        self.enabled, self.calls = True, 0

    @property
    def weight(self):  # model code may read .weight (e.g. its dtype)
        return self.base.weight

    def forward(self, x, *args, **kwargs):
        self.calls += 1
        y = self.base(x, *args, **kwargs)
        if not self.enabled:
            return y
        delta = (self.dropout(x) @ self.lora_A.to(x.dtype).t()) @ self.lora_B.to(x.dtype).t()
        return y + (delta * self.scale).to(y.dtype)


def _is_linear_like(m) -> bool:
    w = getattr(m, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.dim() == 2
        and not isinstance(m, (torch.nn.Embedding, LoRALinear))
        and (isinstance(m, torch.nn.Linear) or "linear" in type(m).__name__.lower())
    )


def _linear_dims(m):
    if hasattr(m, "in_features") and hasattr(m, "out_features"):
        return int(m.in_features), int(m.out_features)
    out_f, in_f = m.weight.shape  # F.linear layout
    return int(in_f), int(out_f)


def attach_lora(lm: QueryLM, rank, alpha, dropout, targets=None, names=None, min_dim=64):
    """Wrap the linear layers inside the transformer blocks. `targets` is an optional regex on module names;
    `names` (when loading a saved adapter) wraps exactly those. Layers with fewer than `min_dim` inputs or
    outputs are skipped (QueryLM's tiny value-embedding gates)."""
    prefix = lm.blocks_path + "."
    found = []
    for name, m in lm.model.named_modules():
        if names is not None:
            if name in names:
                found.append((name, m))
            continue
        if not name.startswith(prefix) or not _is_linear_like(m):
            continue
        if targets and not re.search(targets, name):
            continue
        if min(_linear_dims(m)) < min_dim:
            continue
        found.append((name, m))
    if names is not None and len(found) != len(names):
        missing = sorted(set(names) - {n for n, _ in found})
        raise RuntimeError(f"the adapter's layers are not in this model: {missing[:5]}")
    if not found:
        raise RuntimeError(f"no linear layers found under '{lm.blocks_path}' (check --targets)")
    wrappers = {}
    for name, m in found:
        parent_name, _, child = name.rpartition(".")
        in_f, out_f = _linear_dims(m)
        w = LoRALinear(m, in_f, out_f, rank, alpha, dropout)
        setattr(lm.model.get_submodule(parent_name), child, w)
        wrappers[name] = w
    return wrappers


def detach_lora(lm, wrappers, names):
    for name in names:
        parent_name, _, child = name.rpartition(".")
        setattr(lm.model.get_submodule(parent_name), child, wrappers.pop(name).base)


def set_lora_enabled(wrappers, on: bool):
    for w in wrappers.values():
        w.enabled = on


@torch.no_grad()
def check_lora(lm: QueryLM, wrappers):
    """The adapters must be called by the model, change its output when non-zero, and leave it exactly
    unchanged at initialisation. Custom model code that bypasses module calls would make LoRA a silent no-op."""
    ids, mask = lm.pad_left([lm.encode("Question: What is the capital of France?\n")])
    for w in wrappers.values():
        w.calls = 0
    set_lora_enabled(wrappers, False)
    base = lm.forward(ids, mask).logits.float()
    set_lora_enabled(wrappers, True)
    unused = [n for n, w in wrappers.items() if w.calls == 0]
    if len(unused) == len(wrappers):
        raise RuntimeError("the model never calls the wrapped layers: LoRA cannot work with this model code")
    if unused:
        print(f"[warn] {len(unused)} wrapped layers are never called; removing them: {unused[:3]}", file=sys.stderr)
        detach_lora(lm, wrappers, unused)
    init = lm.forward(ids, mask).logits.float()
    saved = {n: w.lora_B.detach().clone() for n, w in wrappers.items()}
    for w in wrappers.values():
        w.lora_B.normal_(0.0, 0.02)
    changed = lm.forward(ids, mask).logits.float()
    for n, w in wrappers.items():
        w.lora_B.copy_(saved[n])
    if (init - base).abs().max().item() > 1e-6:
        raise RuntimeError("the model with fresh (zero) adapters differs from the base model")
    if (changed - base).abs().max().item() < 1e-4:
        raise RuntimeError("non-zero adapters do not change the model's output: LoRA has no effect")
    n_params = sum(w.lora_A.numel() + w.lora_B.numel() for w in wrappers.values())
    total = sum(p.numel() for p in lm.model.parameters()) - n_params
    print(f"LoRA OK: {len(wrappers)} layers adapted, {n_params / 1e6:.1f}M trainable parameters "
          f"({100 * n_params / total:.2f}% of the model)")
    by_kind = Counter(re.sub(r"\.\d+\.", ".*.", n) for n in wrappers)
    for kind, count in sorted(by_kind.items()):
        print(f"   {count:3d} x {kind}")


def save_adapter(path: Path, wrappers, config: dict):
    weights = {n: {"A": w.lora_A.detach().cpu(), "B": w.lora_B.detach().cpu()} for n, w in wrappers.items()}
    tmp = Path(f"{path}.tmp")
    torch.save({"config": config, "weights": weights}, tmp)
    tmp.replace(path)


def load_adapter(lm: QueryLM, path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    cfg = blob["config"]
    wrappers = attach_lora(lm, cfg["rank"], cfg["alpha"], 0.0, names=list(blob["weights"]))
    with torch.no_grad():
        for n, w in wrappers.items():
            w.lora_A.copy_(blob["weights"][n]["A"])
            w.lora_B.copy_(blob["weights"][n]["B"])
    return wrappers, cfg


# --------------------------------------------------------------------------------------
# training examples
# --------------------------------------------------------------------------------------


def question_prompt(q: str) -> str:
    return f"Question: {q}\n"


def search_prompt(q: str, query: str, passage: str) -> str:
    return f"{question_prompt(q)}{Q_OPEN}{query}{Q_CLOSE} {R_OPEN}{passage}{R_CLOSE}\n{ANSWER_CUE}"


def encode_example(lm: QueryLM, question, answer, search, query, passage, max_answer_tokens):
    """-> (token ids, per-token target flags, position of the decision token)."""
    segs = [(lm.encode(question_prompt(question)), False)]
    dec_pos = len(segs[0][0])
    if search:
        segs.append(([lm.special[Q_OPEN]] + lm.encode(clean_text(query)) + [lm.special[Q_CLOSE]], True))
        segs.append((lm.encode(" ") + [lm.special[R_OPEN]] + lm.encode(clean_text(passage)) + [lm.special[R_CLOSE]]
                     + lm.encode("\n" + ANSWER_CUE), False))
    else:
        segs.append((lm.encode(ANSWER_CUE), True))
    ans = lm.encode(" " + answer)
    ans = ans[:max_answer_tokens] if len(ans) > max_answer_tokens else ans + [lm.eos_id]
    segs.append((ans, True))
    ids = [t for s, _ in segs for t in s]
    target = [flag for s, flag in segs for _ in s]
    return ids, target, dec_pos


def load_joined(labels_dir, data_dir, split):
    lpath, dpath = Path(labels_dir) / f"{split}.jsonl", Path(data_dir) / f"{split}.jsonl"
    for p in (lpath, dpath):
        if not p.exists():
            raise SystemExit(f"{p} not found")
    data = {r["id"]: r for r in read_jsonl(dpath)}
    out, missing = [], 0
    for r in read_jsonl(lpath):
        d = data.get(r["id"])
        if d is None:
            missing += 1
            continue
        out.append((r, d))
    if missing:
        print(f"[warn] {missing} labelled rows of {split} are not in {dpath}", file=sys.stderr)
    return out


def decide_search(r, label_source, unlabeled):
    """True / False, or None to skip the question."""
    if label_source == "dataset":
        return bool(r["source_prior"])
    if r["label"] is None:
        return {"skip": None, "search": True, "no-search": False, "prior": bool(r["source_prior"])}[unlabeled]
    return r["label"] == 1


def build_examples(lm, joined, args, split_name):
    examples, skipped = [], Counter()
    for r, d in joined:
        search = decide_search(r, args.label_source, args.unlabeled)
        if search is None:
            skipped["unlabelled"] += 1
            continue
        s = r.get("search") or {}
        if search and not s.get("query"):
            skipped["no stored query"] += 1
            continue
        ids, target, dec_pos = encode_example(
            lm, format_question(d), gold_text(d), search, s.get("query", ""), s.get("passage", ""), args.max_answer_tokens
        )
        if len(ids) > args.max_len:
            skipped["too long"] += 1
            continue
        examples.append({"id": r["id"], "source": r["source"], "search": search, "ids": ids, "target": target,
                         "dec_pos": dec_pos})
    n_search = sum(e["search"] for e in examples)
    print(f"[{split_name}] {len(examples)} examples ({n_search} search, {len(examples) - n_search} no search)"
          + (f", skipped {dict(skipped)}" if skipped else ""), flush=True)
    return examples


def oversample(examples, min_frac):
    """Repeat the search examples until they are at least min_frac of the training set."""
    s = [e for e in examples if e["search"]]
    n_d = len(examples) - len(s)
    if not s or min_frac <= 0 or len(s) / len(examples) >= min_frac:
        return examples, 1
    factor = max(1, round(min_frac / (1 - min_frac) * n_d / len(s)))
    return examples + s * (factor - 1), factor


# --------------------------------------------------------------------------------------
# batches and losses
# --------------------------------------------------------------------------------------


def collate(lm, batch, decision_weight=1.0):
    """Left-padded ids, attention mask, target mask, and per-token loss weights (the decision token gets
    `decision_weight`, the other target tokens 1)."""
    ids, mask = lm.pad_left([e["ids"] for e in batch])
    T = ids.shape[1]
    tmask = torch.zeros_like(ids, dtype=torch.bool)
    weights = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)
    for i, e in enumerate(batch):
        off = T - len(e["ids"])
        tmask[i, off:] = torch.tensor(e["target"], dtype=torch.bool)
        weights[i, off:] = tmask[i, off:].float()
        weights[i, off + e["dec_pos"]] = decision_weight
    return ids, mask, tmask, weights


def batch_loss(lm, batch, decision_weight=1.0):
    """Weighted sum of the cross-entropy over the target tokens, and the sum of the weights."""
    ids, mask, tmask, weights = collate(lm, batch, decision_weight)
    logits = lm.forward(ids, mask).logits
    sel = tmask[:, 1:]
    ce = F.cross_entropy(logits[:, :-1][sel].float(), ids[:, 1:][sel], reduction="none")
    w = weights[:, 1:][sel]
    return (ce * w).sum(), float(w.sum())


def epoch_batches(examples, epoch, seed, budget, max_bs):
    """Random order, but similar lengths together (little padding); deterministic per epoch (for resuming)."""
    rng = random.Random(seed * 1000 + epoch)
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    for c in range(0, len(order), 512):
        chunk = order[c:c + 512]
        for b in make_batches([len(examples[i]["ids"]) for i in chunk], budget, max_bs):
            batches.append([chunk[j] for j in b])
    rng.shuffle(batches)
    return batches


def auroc(scores, labels):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return None
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.inference_mode()
def val_metrics(lm, examples, budget, max_bs):
    """Loss on the targets, and how well the decision token is predicted."""
    tot_loss, tot_tok, q, y = 0.0, 0, [], []
    wq, ans = lm.special[Q_OPEN], lm.answer_first_id
    for b in make_batches([len(e["ids"]) for e in examples], budget, max_bs):
        batch = [examples[i] for i in b]
        ids, mask, tmask, _ = collate(lm, batch)
        logits = lm.forward(ids, mask).logits
        sel = tmask[:, 1:]
        tot_loss += F.cross_entropy(logits[:, :-1][sel].float(), ids[:, 1:][sel], reduction="sum").item()
        tot_tok += int(sel.sum())
        T = ids.shape[1]
        for i, e in enumerate(batch):
            p = torch.softmax(logits[i, T - len(e["ids"]) + e["dec_pos"] - 1].float(), -1)
            q.append((p[wq] / (p[wq] + p[ans] + 1e-12)).item())
            y.append(e["search"])
    q, y = np.array(q), np.array(y)
    return {
        "loss": tot_loss / max(tot_tok, 1),
        "decision_acc": float(((q > 0.5) == y).mean()),
        "decision_auroc": auroc(q, y),
        "predicted_search_rate": float((q > 0.5).mean()),
        "true_search_rate": float(y.mean()),
    }


def fit_budget(lm, wrappers, budget, max_len):
    """Largest token budget per micro-batch (halving from --batch-tokens) whose forward+backward fits on the GPU."""
    if not str(lm.device).startswith("cuda"):
        return budget
    while budget >= 256:
        try:
            n = max(1, budget // max_len)
            ids, mask = lm.pad_left([[lm.eos_id] * max_len for _ in range(n)])
            logits = lm.forward(ids, mask).logits
            logits[:, :-1].float().logsumexp(-1).mean().backward()
            del logits
            for w in wrappers.values():
                w.lora_A.grad = w.lora_B.grad = None
            torch.cuda.empty_cache()
            return budget
        except torch.cuda.OutOfMemoryError:
            for w in wrappers.values():
                w.lora_A.grad = w.lora_B.grad = None
            torch.cuda.empty_cache()
            budget //= 2
            print(f"[memory] lowering --batch-tokens to {budget}", flush=True)
    raise SystemExit("not enough GPU memory even for 256 tokens per micro-batch")


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------


def load_model(args):
    device, dtype = pick_device_dtype(args.device, args.dtype)
    print(f"loading {args.model}@{args.revision} on {device} ({str(dtype).replace('torch.', '')}) ...", flush=True)
    lm = QueryLM(args.model, args.revision, device, dtype)
    for p in lm.model.parameters():
        p.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    return lm


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))  # cosine to 10%


def cmd_train(args):
    out = Path(args.out_dir or f"lora_{args.label_source}")
    out.mkdir(parents=True, exist_ok=True)
    lm = load_model(args)
    torch.manual_seed(args.seed)  # the adapters' random start values: same seed, same run
    wrappers = attach_lora(lm, args.rank, args.alpha, args.dropout, args.targets)
    check_lora(lm, wrappers)

    train_ex = build_examples(lm, load_joined(args.labels_dir, args.data_dir, args.train_split), args, args.train_split)
    if args.max_train_examples:
        train_ex = random.Random(args.seed).sample(train_ex, min(args.max_train_examples, len(train_ex)))
    val_ex = build_examples(lm, load_joined(args.labels_dir, args.data_dir, args.val_split), args, args.val_split)
    val_ex = random.Random(args.seed).sample(val_ex, min(args.max_val_examples, len(val_ex)))
    factor = 1
    if args.label_source == "model":
        train_ex, factor = oversample(train_ex, args.min_search_frac)
        if factor > 1:
            print(f"[{args.train_split}] search examples repeated x{factor} -> "
                  f"{sum(e['search'] for e in train_ex) / len(train_ex):.0%} search", flush=True)

    budget = fit_budget(lm, wrappers, args.batch_tokens, max(len(e["ids"]) for e in train_ex))
    plan = [epoch_batches(train_ex, ep, args.seed, budget, args.max_batch_size) for ep in range(args.epochs)]
    steps_per_epoch = [math.ceil(len(b) / args.accum) for b in plan]
    total_steps = sum(steps_per_epoch)
    warmup = max(1, int(args.warmup * total_steps))
    params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, warmup))

    config = {
        "base_model": args.model, "revision": args.revision, "commit": lm.commit, "label_source": args.label_source,
        "unlabeled": args.unlabeled, "oversample": factor, "rank": args.rank, "alpha": args.alpha,
        "dropout": args.dropout, "targets": args.targets, "lr": args.lr, "epochs": args.epochs, "accum": args.accum,
        "decision_weight": args.decision_weight,
        "batch_tokens": budget, "n_train": len(train_ex), "max_answer_tokens": args.max_answer_tokens,
        "max_len": args.max_len, "seed": args.seed, "train_split": args.train_split, "labels_dir": str(args.labels_dir),
    }
    ckpt_path = out / "checkpoint.pt"
    start_epoch, start_batch, step = 0, 0, 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck["config"] != config:
            raise SystemExit(f"{ckpt_path} comes from a run with other settings: use another --out-dir or delete it")
        with torch.no_grad():
            for n, w in wrappers.items():
                w.lora_A.copy_(ck["weights"][n]["A"])
                w.lora_B.copy_(ck["weights"][n]["B"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, start_batch, step = ck["epoch"], ck["batch"], ck["step"]
        print(f"resuming from step {step} (epoch {start_epoch + 1}, batch {start_batch})", flush=True)

    def save_checkpoint(epoch, batch):
        weights = {n: {"A": w.lora_A.detach().cpu(), "B": w.lora_B.detach().cpu()} for n, w in wrappers.items()}
        tmp = Path(f"{ckpt_path}.tmp")
        torch.save({"config": config, "weights": weights, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "batch": batch, "step": step}, tmp)
        tmp.replace(ckpt_path)

    log = open(out / "train_log.jsonl", "a")
    if start_epoch == 0 and start_batch == 0:
        m = val_metrics(lm, val_ex, budget, args.max_batch_size)
        print(f"before training: val loss {m['loss']:.3f}, decision accuracy {m['decision_acc']:.3f}, "
              f"AUROC {m['decision_auroc']}", flush=True)
        log.write(json.dumps({"step": 0, "val": m}) + "\n")
    print(f"training: {total_steps} optimizer steps ({args.epochs} epochs x ~{steps_per_epoch[0]}), "
          f"{budget} tokens per micro-batch, {args.accum} micro-batches per step", flush=True)
    for w in wrappers.values():
        w.train()
    stopped = False
    t0, step0, run_loss, run_tok = time.time(), step, 0.0, 0
    for epoch in range(start_epoch, args.epochs):
        batches = plan[epoch]
        b0 = start_batch if epoch == start_epoch else 0
        for bi in range(b0, len(batches)):
            batch = [train_ex[i] for i in batches[bi]]
            try:
                loss, ntok = batch_loss(lm, batch, args.decision_weight)
                (loss / max(ntok, 1) / args.accum).backward()
            except torch.cuda.OutOfMemoryError:
                raise SystemExit(f"out of GPU memory on a batch of {len(batch)}: lower --batch-tokens")
            run_loss, run_tok = run_loss + loss.item(), run_tok + ntok
            if (bi + 1) % args.accum and bi + 1 < len(batches):
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                elapsed = time.time() - t0
                eta = elapsed / max(1, step - step0) * (total_steps - step)
                print(f"step {step}/{total_steps}  epoch {epoch + 1}  weighted loss {run_loss / max(run_tok, 1):.4f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}  {elapsed / 60:.1f} min, ~{eta / 60:.0f} min left", flush=True)
                log.write(json.dumps({"step": step, "epoch": epoch + 1, "loss": run_loss / max(run_tok, 1),
                                      "lr": sched.get_last_lr()[0]}) + "\n")
                log.flush()
                run_loss, run_tok = 0.0, 0
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(epoch, bi + 1)
            if args.max_steps and step >= args.max_steps:
                save_checkpoint(epoch, bi + 1)
                stopped = True
                break
        if stopped:
            break
        for w in wrappers.values():
            w.eval()
        m = val_metrics(lm, val_ex, budget, args.max_batch_size)
        for w in wrappers.values():
            w.train()
        print(f"epoch {epoch + 1}: val loss {m['loss']:.3f}, decision accuracy {m['decision_acc']:.3f}, "
              f"AUROC {m['decision_auroc']}, predicted search rate {m['predicted_search_rate']:.2f} "
              f"(true {m['true_search_rate']:.2f})", flush=True)
        log.write(json.dumps({"step": step, "epoch": epoch + 1, "val": m}) + "\n")
        log.flush()
        save_adapter(out / f"adapter_epoch{epoch + 1}.pt", wrappers, config)
        save_checkpoint(epoch + 1, 0)
    log.close()
    for w in wrappers.values():
        w.eval()
    if stopped:
        print(f"stopped after {step} steps (--max-steps); rerun the same command to continue", flush=True)
        return
    save_adapter(out / "adapter.pt", wrappers, config)
    ckpt_path.unlink(missing_ok=True)  # finished: the adapter replaces the resume checkpoint
    print(f"saved {out / 'adapter.pt'}", flush=True)
    if not args.no_eval:
        evaluate(lm, wrappers, args, out, config)


@torch.inference_mode()
def decision_probs(lm, questions, args):
    """P(<WEB_QUERY>) / (P(<WEB_QUERY>) + P("Answer")) for the token after 'Question: {q}\\n'."""
    wq, ans = lm.special[Q_OPEN], lm.answer_first_id

    def fn(batch):
        ids, mask = lm.pad_left(batch)
        p = torch.softmax(lm.forward(ids, mask).logits[:, -1, :].float(), -1)
        return [(p[i, wq] / (p[i, wq] + p[i, ans] + 1e-12)).item() for i in range(len(batch))]

    seqs = [lm.encode(question_prompt(q)) for q in questions]
    return run_batched(fn, seqs, [len(s) for s in seqs], args.batch_tokens, args.max_batch_size)


def evaluate(lm, wrappers, args, out_dir: Path, config: dict):
    """Decision quality on all questions of the split, and end-to-end accuracy on the gradable ones:
    the fine-tuned model answers every question both without search and with the labelling run's passage
    (same passages for every model, so only the decisions and the answering differ)."""
    split = args.eval_split
    joined = load_joined(args.labels_dir, args.data_dir, split)
    if args.eval_max:
        joined = random.Random(args.seed).sample(joined, min(args.eval_max, len(joined)))
    questions = [format_question(d) for _, d in joined]
    print(f"\n[eval {split}] {len(joined)} questions: decision probabilities ...", flush=True)
    q_ft = decision_probs(lm, questions, args)
    set_lora_enabled(wrappers, False)
    q_base = decision_probs(lm, questions, args)
    set_lora_enabled(wrappers, True)

    gidx = [i for i, (_, d) in enumerate(joined) if grading_mode(d) != "long" and (joined[i][0].get("search") or {})]
    ban = [lm.special[Q_OPEN]]
    gen = lambda b: lm.generate(b, ANSWER_MAX_NEW, lm.eos_id, banned=ban)  # noqa: E731
    print(f"[eval {split}] answering {len(gidx)} gradable questions without and with search ...", flush=True)
    ids_ns = [lm.encode(question_prompt(questions[i]) + ANSWER_CUE) for i in gidx]
    ids_s = [lm.encode(search_prompt(questions[i], joined[i][0]["search"]["query"], joined[i][0]["search"]["passage"]))
             for i in gidx]
    a_ns = run_batched(gen, ids_ns, [len(x) for x in ids_ns], args.batch_tokens, args.max_batch_size)
    a_s = run_batched(gen, ids_s, [len(x) for x in ids_s], args.batch_tokens, args.max_batch_size)

    rows, ok_ns, ok_s, dec, q_g, base_ns, base_s = [], [], [], [], [], [], []
    graded = dict(zip(gidx, zip(a_ns, a_s)))
    for i, (r, d) in enumerate(joined):
        row = {"id": r["id"], "source": r["source"], "p_search": q_ft[i], "p_search_base": q_base[i],
               "decides_search": q_ft[i] > 0.5, "label_model": r["label"], "label_dataset": int(bool(r["source_prior"]))}
        if i in graded:
            ans_ns, ans_s = (lm.answer_from(g)["answer"] for g in graded[i])
            c_ns, c_s = grade(d, ans_ns)[0], grade(d, ans_s)[0]
            row.update({"answer_no_search": ans_ns, "answer_search": ans_s, "correct_no_search": c_ns,
                        "correct_search": c_s})
            ok_ns.append(c_ns)
            ok_s.append(c_s)
            dec.append(q_ft[i] > 0.5)
            q_g.append(q_ft[i])
            base_ns.append(bool((r.get("no_search") or {}).get("correct")))
            base_s.append(bool((r.get("search") or {}).get("correct")))
        rows.append(row)
    ok_ns, ok_s, dec, q_g = map(np.array, (ok_ns, ok_s, dec, q_g))

    def acc(choose):  # choose[i] True = search
        return float(np.where(choose, ok_s, ok_ns).mean()) if len(ok_s) else None

    methods = {
        "never search": (0.0, acc(np.zeros(len(ok_s), bool))),
        "always search": (1.0, acc(np.ones(len(ok_s), bool))),
        "fine-tuned model decides": (float(dec.mean()) if len(dec) else None, acc(dec)),
        "oracle (best of both)": (float((~ok_ns & ok_s).mean()) if len(ok_s) else None,
                                  float((ok_ns | ok_s).mean()) if len(ok_s) else None),
        "base model, never (few-shot)": (0.0, float(np.mean(base_ns)) if base_ns else None),
        "base model, always (few-shot)": (1.0, float(np.mean(base_s)) if base_s else None),
    }
    curve = []
    if len(q_g):
        for t in sorted(set(np.quantile(q_g, np.linspace(0, 1, 21)).tolist()) | {0.5, 1.01}):
            choose = q_g >= t
            curve.append({"threshold": t, "search_rate": float(choose.mean()), "accuracy": acc(choose)})
    lab_m = [(r["p_search"], r["label_model"]) for r in rows if r["label_model"] is not None]
    per_source = defaultdict(list)
    for r in rows:
        per_source[r["source"]].append(r["decides_search"])
    result = {
        "split": split, "adapter_config": config, "n_questions": len(rows), "n_gradable": int(len(ok_s)),
        "methods": {k: {"search_rate": v[0], "accuracy": v[1]} for k, v in methods.items()},
        "decision_auroc_vs_model_labels": auroc([p for p, _ in lab_m], [l == 1 for _, l in lab_m]) if lab_m else None,
        "decision_auroc_vs_dataset_labels": auroc([r["p_search"] for r in rows], [r["label_dataset"] for r in rows]),
        "search_rate_by_source": {s: float(np.mean(v)) for s, v in sorted(per_source.items())},
        "base_model_mean_p_search": float(np.mean(q_base)),
        "curve": curve,
    }
    with open(out_dir / f"eval_{split}.json", "w") as f:
        json.dump(result, f, indent=2)
    with open(out_dir / f"eval_{split}_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _plot_curve(result, out_dir / f"eval_{split}_curve.png")

    pct = lambda x: "   -" if x is None else f"{100 * x:5.1f}"  # noqa: E731
    print(f"\n[eval {split}] {len(ok_s)} gradable questions (PopQA, NQ, TriviaQA, GSM8K)")
    print(f"{'method':<32}{'search %':>9}{'accuracy %':>12}")
    for k, (rate, a) in methods.items():
        print(f"{k:<32}{pct(rate):>9}{pct(a):>12}")
    print(f"decision AUROC: vs model labels {result['decision_auroc_vs_model_labels']}, "
          f"vs dataset labels {result['decision_auroc_vs_dataset_labels']}")
    print("fine-tuned model searches for: " + ", ".join(f"{s} {100 * v:.0f}%" for s, v in
                                                       result["search_rate_by_source"].items()))
    print(f"base model's own P(search) on average: {result['base_model_mean_p_search']:.3f}")
    print(f"wrote eval_{split}.json, eval_{split}_rows.jsonl and eval_{split}_curve.png to {out_dir}/")
    return result


def _plot_curve(result, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    c = result["curve"]
    if not c:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([100 * p["search_rate"] for p in c], [100 * p["accuracy"] for p in c], "-o", ms=3,
            label="fine-tuned, threshold on P(search)")
    for name, mark in (("never search", "s"), ("always search", "^"), ("fine-tuned model decides", "*"),
                       ("oracle (best of both)", "D")):
        m = result["methods"][name]
        if m["accuracy"] is not None and m["search_rate"] is not None:
            ax.plot(100 * m["search_rate"], 100 * m["accuracy"], mark, ms=9, label=name)
    ax.set_xlabel("questions searched (%)")
    ax.set_ylabel("answer accuracy (%)")
    ax.set_title(f"{result['adapter_config'].get('label_source', '')} labels, {result['split']} split")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_eval(args):
    adapter = Path(args.adapter)
    path = adapter / "adapter.pt" if adapter.is_dir() else adapter
    lm = load_model(args)
    wrappers, config = load_adapter(lm, path)
    print(f"loaded {path}: {len(wrappers)} adapted layers, trained on {config.get('label_source')} labels")
    for w in wrappers.values():
        w.eval()
    evaluate(lm, wrappers, args, Path(args.out_dir) if args.out_dir else path.parent, config)


def cmd_check(args):
    """Smoke test on the real model: LoRA attaches and works, and a few steps teach the decision."""
    lm = load_model(args)
    torch.manual_seed(args.seed)
    wrappers = attach_lora(lm, args.rank, args.alpha, args.dropout, args.targets)
    check_lora(lm, wrappers)
    ex = build_examples(lm, load_joined(args.labels_dir, args.data_dir, args.split), args, args.split)
    if not ex:
        raise SystemExit("no examples")
    before = val_metrics(lm, ex, args.batch_tokens, args.max_batch_size)
    params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=args.lr)
    rng = random.Random(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        batch = rng.sample(ex, min(len(ex), 8))
        loss, ntok = batch_loss(lm, batch, args.decision_weight)
        (loss / max(ntok, 1)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 1 or step % 10 == 0:
            print(f"   step {step}: loss {loss.item() / max(ntok, 1):.3f}", flush=True)
    after = val_metrics(lm, ex, args.batch_tokens, args.max_batch_size)
    print(f"\ncheck ({args.steps} steps, {time.time() - t0:.0f}s) on {len(ex)} pilot examples:")
    for k in ("loss", "decision_acc", "decision_auroc", "predicted_search_rate"):
        print(f"   {k:<22} before {before[k]}   after {after[k]}")
    ok = after["loss"] < before["loss"]
    print("LoRA training works" if ok else "!! loss did not go down: something is wrong")
    if not ok:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default=MODEL_NAME)
        p.add_argument("--revision", default="main")
        p.add_argument("--device", default="auto")
        p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        p.add_argument("--labels-dir", default="labels", help="output folder of label_with_model.py")
        p.add_argument("--data-dir", default="data", help="output folder of collect_datasets.py")
        p.add_argument("--batch-tokens", type=int, default=4096, help="padded tokens per micro-batch")
        p.add_argument("--max-batch-size", type=int, default=32)
        p.add_argument("--seed", type=int, default=0)

    def lora(p):
        p.add_argument("--label-source", default="dataset", choices=["dataset", "model"])
        p.add_argument("--unlabeled", default="skip", choices=["skip", "search", "no-search", "prior"],
                       help="model labels: what to do with questions answered wrongly both ways")
        p.add_argument("--rank", type=int, default=16)
        p.add_argument("--alpha", type=float, default=32)
        p.add_argument("--dropout", type=float, default=0.0)
        p.add_argument("--targets", default=None, help="regex on layer names to adapt (default: all in the blocks)")
        p.add_argument("--max-answer-tokens", type=int, default=64, help="long answers (Dolly, SmolTalk) are cut")
        p.add_argument("--decision-weight", type=float, default=10.0,
                       help="loss weight of the decision token (<WEB_QUERY> or 'Answer') vs. 1 for the other tokens")
        p.add_argument("--max-len", type=int, default=1024, help="longer examples are skipped")

    p = sub.add_parser("train", help="train an adapter, then evaluate it")
    common(p)
    lora(p)
    p.add_argument("--out-dir", default=None, help="default: lora_<label-source>")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="val")
    p.add_argument("--eval-split", default="test")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    p.add_argument("--accum", type=int, default=4, help="micro-batches per optimizer step")
    p.add_argument("--min-search-frac", type=float, default=0.3, help="model labels: oversample search examples")
    p.add_argument("--max-train-examples", type=int, default=0)
    p.add_argument("--max-val-examples", type=int, default=1000)
    p.add_argument("--eval-max", type=int, default=0, help="evaluate on at most N questions (0 = all)")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=200, help="checkpoint every N steps (resume after a crash)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke tests); rerun to continue")
    p.add_argument("--no-eval", action="store_true")

    p = sub.add_parser("eval", help="evaluate a saved adapter")
    common(p)
    p.add_argument("--adapter", required=True, help="adapter.pt or the folder that contains it")
    p.add_argument("--eval-split", default="test")
    p.add_argument("--eval-max", type=int, default=0)
    p.add_argument("--out-dir", default=None, help="default: the adapter's folder")

    p = sub.add_parser("check", help="smoke test: LoRA works on this model and a few steps learn")
    common(p)
    lora(p)
    p.set_defaults(labels_dir="labels_pilot")
    p.add_argument("--split", default="val")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)

    args = ap.parse_args(argv)
    {"train": cmd_train, "eval": cmd_eval, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
