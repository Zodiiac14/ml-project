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
  combined  teacher-force dataset routes for query/answer generation and supervise only the first token
            with the model label. A missing label masks that decision but retains generation supervision.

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
  python finetune_lora.py train --label-source combined --eval-split val
  python finetune_lora.py eval  --adapter lora_dataset
"""

from __future__ import annotations

import argparse
import hashlib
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


CONTEXT, DECISION, QUERY, ANSWER = range(4)


def encode_example(lm: QueryLM, question, answer, search, query, passage, max_answer_tokens):
    """Return the teacher-forced input, loss roles and decision position."""
    segs = [(lm.encode(question_prompt(question)), CONTEXT)]
    dec_pos = len(segs[0][0])
    if search:
        segs.append(([lm.special[Q_OPEN]], DECISION))
        segs.append((lm.encode(clean_text(query)) + [lm.special[Q_CLOSE]], QUERY))
        segs.append((lm.encode(" ") + [lm.special[R_OPEN]] + lm.encode(clean_text(passage)) + [lm.special[R_CLOSE]]
                     + lm.encode("\n" + ANSWER_CUE), CONTEXT))
    else:
        cue = lm.encode(ANSWER_CUE)
        segs.extend([(cue[:1], DECISION), (cue[1:], ANSWER)])
    ans = lm.encode(" " + answer)
    ans = ans[:max_answer_tokens] if len(ans) > max_answer_tokens else ans + [lm.eos_id]
    segs.append((ans, ANSWER))
    ids = [t for tokens, _ in segs for t in tokens]
    roles = [role for tokens, role in segs for _ in tokens]
    return ids, roles, dec_pos


def load_joined(labels_dir, data_dir, split):
    lpath, dpath = Path(labels_dir) / f"{split}.jsonl", Path(data_dir) / f"{split}.jsonl"
    for p in (lpath, dpath):
        if not p.exists():
            raise SystemExit(f"{p} not found")
    rows = read_jsonl(dpath)
    data = {r["id"]: r for r in rows}
    if len(data) != len(rows):
        raise ValueError(f"duplicate ids in {dpath}")
    seen, out = set(), []
    for r in read_jsonl(lpath):
        d = data.get(r["id"])
        if (r["id"] in seen or d is None or r["source"] != d["source"]
                or r["source_prior"] != d["needs_search"] or r["question"] != format_question(d)[:500]):
            raise ValueError(f"duplicate or misaligned label {r['id']} in {lpath}")
        seen.add(r["id"])
        out.append((r, d))
    return out


def decide_search(r, label_source, unlabeled):
    """True / False, or None to skip the question."""
    if label_source in ("dataset", "combined"):
        return bool(r["source_prior"])
    if r["label"] is None:
        return {"skip": None, "search": True, "no-search": False, "prior": bool(r["source_prior"])}[unlabeled]
    return r["label"] == 1


def build_examples(lm, joined, args, split_name):
    examples, skipped = [], Counter()
    combined = args.label_source == "combined"
    augment = combined and split_name == "train" and args.chat_fraction > 0
    if augment:
        from form_test import chat
    for r, d in joined:
        search = decide_search(r, args.label_source, args.unlabeled)
        if search is None:
            skipped["unlabelled"] += 1
            continue
        s = r.get("search") or {}
        if search and not s.get("query"):
            skipped["no stored query"] += 1
            continue
        question = format_question(d)
        if augment and grading_mode(d) != "long":
            key = f"{args.seed}:{r['id']}"
            if random.Random(key).random() < args.chat_fraction:
                question = chat(question, key)
        ids, roles, dec_pos = encode_example(
            lm, question, gold_text(d), search, s.get("query", ""), s.get("passage", ""), args.max_answer_tokens
        )
        decision = r["label"] if combined else int(search)
        if decision not in (0, 1, None):
            raise ValueError(f"invalid decision for {r['id']}")
        if decision is None:
            roles[dec_pos] = CONTEXT
        if len(ids) > args.max_len:
            skipped["too long"] += 1
            continue
        examples.append({"id": r["id"], "source": r["source"], "search": search, "ids": ids, "roles": roles,
                         "dec_pos": dec_pos, "decision": decision})
    n_search = sum(e["search"] for e in examples)
    print(f"[{split_name}] {len(examples)} examples ({n_search} search, {len(examples) - n_search} no search)"
          + (f", skipped {dict(skipped)}" if skipped else ""), flush=True)
    if combined:
        print(f"[{split_name}] model decisions (None masked) {dict(Counter(e['decision'] for e in examples))}")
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


def collate(lm, batch):
    """The decision target can differ from the teacher-forced token in the input.

    In a causal model the decision is predicted from the question alone. Later
    predictions can still condition on the dataset route, including its evidence.
    """
    ids, mask = lm.pad_left([e["ids"] for e in batch])
    targets, roles = ids.clone(), torch.zeros_like(ids)
    for i, e in enumerate(batch):
        off = ids.shape[1] - len(e["ids"])
        roles[i, off:] = torch.as_tensor(e["roles"])
        if e["decision"] is not None:
            targets[i, off + e["dec_pos"]] = lm.special[Q_OPEN] if e["decision"] else lm.answer_first_id
    return ids, mask, targets, roles


def token_losses(logits, targets, roles):
    selected = roles[:, 1:] != CONTEXT
    ce = F.cross_entropy(logits[:, :-1][selected].float(), targets[:, 1:][selected], reduction="none")
    return ce, roles[:, 1:][selected]


def batch_loss(lm, batch, decision_weight=1.0, query_weight=1.0, answer_weight=1.0):
    """Weighted sum of the three token losses, normalized by total weight in the caller."""
    ids, mask, targets, roles = collate(lm, batch)
    ce, groups = token_losses(lm.forward(ids, mask).logits, targets, roles)
    weights = ce.new_tensor([0., decision_weight, query_weight, answer_weight])[groups]
    return (ce * weights).sum(), float(weights.sum())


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
    losses = torch.zeros(4, dtype=torch.float64, device=lm.device)
    counts = torch.zeros_like(losses)
    q, y = [], []
    wq, ans = lm.special[Q_OPEN], lm.answer_first_id
    for b in make_batches([len(e["ids"]) for e in examples], budget, max_bs):
        batch = [examples[i] for i in b]
        ids, mask, targets, roles = collate(lm, batch)
        logits = lm.forward(ids, mask).logits
        ce, groups = token_losses(logits, targets, roles)
        for role in (DECISION, QUERY, ANSWER):
            losses[role] += ce[groups == role].sum()
            counts[role] += (groups == role).sum()
        idx = roles[:, 1:] == DECISION
        probs = torch.softmax(logits[:, :-1][idx].float(), -1)
        q.extend((probs[:, wq] / (probs[:, wq] + probs[:, ans] + 1e-12)).tolist())
        y.extend((targets[:, 1:][idx] == wq).tolist())
    q, y = np.array(q), np.array(y)
    return {
        "loss": float(losses.sum() / counts.sum().clamp_min(1)),
        "token_ce": {name: float(losses[i] / counts[i]) if counts[i] else None
                     for i, name in enumerate(("decision", "query", "answer"), start=1)},
        "n_decisions": len(y),
        "decision_acc": float(((q > 0.5) == y).mean()) if len(y) else None,
        "decision_auroc": auroc(q, y),
        "predicted_search_rate": float((q > 0.5).mean()) if len(y) else None,
        "true_search_rate": float(y.mean()) if len(y) else None,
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

    train_rows = load_joined(args.labels_dir, args.data_dir, args.train_split)
    val_rows = load_joined(args.labels_dir, args.data_dir, args.val_split)
    if args.label_source == "combined":
        if {r["id"] for r, _ in train_rows}.intersection(r["id"] for r, _ in val_rows):
            raise ValueError("overlapping train and validation ids")
        # For short GPU checks, sample before tokenizing all 24k questions.
        if args.max_train_examples:
            rng = random.Random(args.seed)
            train_rows = rng.sample(train_rows, min(args.max_train_examples, len(train_rows)))
    train_ex = build_examples(lm, train_rows, args, args.train_split)
    if args.max_train_examples and args.label_source != "combined":
        train_ex = random.Random(args.seed).sample(train_ex, min(args.max_train_examples, len(train_ex)))
    val_ex = build_examples(lm, val_rows, args, args.val_split)
    val_ex = random.Random(args.seed).sample(val_ex, min(args.max_val_examples, len(val_ex)))
    del train_rows, val_rows
    if not train_ex or not val_ex:
        raise ValueError("empty training or validation sample")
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
    if args.label_source == "combined" or (args.query_weight, args.answer_weight) != (1., 1.):
        digest = hashlib.sha256()
        for e in train_ex:
            digest.update(json.dumps(e, sort_keys=True).encode())
        config.update(query_weight=args.query_weight, answer_weight=args.answer_weight, chat_fraction=args.chat_fraction,
                      max_batch_size=args.max_batch_size, warmup=args.warmup, steps_per_epoch=steps_per_epoch,
                      train_sha256=digest.hexdigest(), n_decisions=sum(e["decision"] is not None for e in train_ex))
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
        if "rng" in ck:
            torch.set_rng_state(ck["rng"])
            if ck["cuda_rng"] is not None:
                torch.cuda.set_rng_state(ck["cuda_rng"], lm.device)
        start_epoch, start_batch, step = ck["epoch"], ck["batch"], ck["step"]
        del ck
        print(f"resuming from step {step} (epoch {start_epoch + 1}, batch {start_batch})", flush=True)

    def save_checkpoint(epoch, batch):
        weights = {n: {"A": w.lora_A.detach().cpu(), "B": w.lora_B.detach().cpu()} for n, w in wrappers.items()}
        tmp = Path(f"{ckpt_path}.tmp")
        torch.save({"config": config, "weights": weights, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "batch": batch, "step": step, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(lm.device) if str(lm.device).startswith("cuda") else None}, tmp)
        tmp.replace(ckpt_path)

    log = open(out / "train_log.jsonl", "a")
    if start_epoch == 0 and start_batch == 0:
        m = val_metrics(lm, val_ex, budget, args.max_batch_size)
        print(f"before training: val {m}", flush=True)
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
                loss, ntok = batch_loss(lm, batch, args.decision_weight, args.query_weight, args.answer_weight)
                (loss / max(ntok, 1) / args.accum).backward()
            except torch.cuda.OutOfMemoryError:
                raise SystemExit(f"out of GPU memory on a batch of {len(batch)}: lower --batch-tokens")
            run_loss, run_tok = run_loss + loss.item(), run_tok + ntok
            if (bi + 1) % args.accum and bi + 1 < len(batches):
                continue
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 0 and args.label_source == "combined":
                if norm.item() == 0:
                    raise RuntimeError("zero adapter gradient at first optimizer step")
                print(f"First LoRA gradient norm {norm.item():.6g}", flush=True)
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
        print(f"epoch {epoch + 1}: val {m}", flush=True)
        log.write(json.dumps({"step": step, "epoch": epoch + 1, "val": m}) + "\n")
        log.flush()
        save_adapter(out / f"adapter_epoch{epoch + 1}.pt", wrappers, config)
        save_checkpoint(epoch + 1, 0)
    log.close()
    for w in wrappers.values():
        w.eval()
    if stopped:
        print(f"stopped after {step} steps; rerun without --max-steps to complete training", flush=True)
        return
    save_adapter(out / "adapter.pt", wrappers, config)
    # A preempted combined job may still need evaluation. Keep the last
    # optimizer checkpoint so a restart skips all completed training epochs.
    if args.label_source != "combined":
        ckpt_path.unlink(missing_ok=True)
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
    out_dir.mkdir(parents=True, exist_ok=True)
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
    if not np.isfinite(q_ft).all() or not np.isfinite(q_base).all():
        raise RuntimeError("non-finite retrieval probabilities")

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
    factual = [r for r in rows if r["label_dataset"] and r["label_model"] is not None]
    per_source = defaultdict(list)
    for r in rows:
        per_source[r["source"]].append(r["decides_search"])
    result = {
        "split": split, "adapter_config": config, "n_questions": len(rows), "n_gradable": int(len(ok_s)),
        "methods": {k: {"search_rate": v[0], "accuracy": v[1]} for k, v in methods.items()},
        "base_outcomes_with_adapter_decisions": {
            "accuracy": float(np.where(dec, base_s, base_ns).mean()) if base_ns else None,
            "search_rate": float(dec.mean()) if len(dec) else None,
        },
        "n_factual_labeled": len(factual),
        "decision_auroc_factual": auroc([r["p_search"] for r in factual], [r["label_model"] for r in factual]),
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
        loss, ntok = batch_loss(lm, batch, args.decision_weight, args.query_weight, args.answer_weight)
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
        p.add_argument("--label-source", default="dataset", choices=["dataset", "model", "combined"])
        p.add_argument("--unlabeled", default="skip", choices=["skip", "search", "no-search", "prior"],
                       help="model labels: what to do with questions answered wrongly both ways")
        p.add_argument("--rank", type=int, default=16)
        p.add_argument("--alpha", type=float, default=32)
        p.add_argument("--dropout", type=float, default=0.0)
        p.add_argument("--targets", default=None, help="regex on layer names to adapt (default: all in the blocks)")
        p.add_argument("--max-answer-tokens", type=int, default=64, help="long answers (Dolly, SmolTalk) are cut")
        p.add_argument("--decision-weight", type=float, default=10.0,
                       help="loss weight of the decision token (<WEB_QUERY> or 'Answer') vs. 1 for the other tokens")
        p.add_argument("--query-weight", type=float, default=1.0)
        p.add_argument("--answer-weight", type=float, default=1.0)
        p.add_argument("--max-len", type=int, default=1024, help="longer examples are skipped")

    p = sub.add_parser("train", help="train an adapter, then evaluate it")
    common(p)
    lora(p)
    p.add_argument("--out-dir", default=None, help="default: lora_<label-source>")
    p.add_argument("--train-split", default="train")
    p.add_argument("--chat-fraction", type=float, default=0.0,
                   help="wrap this fraction of gradable combined training questions in chat prompts")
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
    p.set_defaults(labels_dir="labels_pilot", chat_fraction=0.0)
    p.add_argument("--split", default="val")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)

    args = ap.parse_args(argv)
    if args.cmd == "train" and min(args.epochs, args.accum, args.max_val_examples, args.log_every) < 1:
        ap.error("epochs, accum, max-val-examples and log-every must be positive")
    if args.cmd in ("train", "check"):
        weights = (args.decision_weight, args.query_weight, args.answer_weight)
        if not all(math.isfinite(v) and v >= 0 for v in weights) or max(weights) == 0:
            ap.error("loss weights must be finite and nonnegative with at least one positive value")
        if not 0 <= args.chat_fraction <= 1 or (args.chat_fraction and args.label_source != "combined"):
            ap.error("--chat-fraction must be in [0,1] and requires combined training")
        if args.label_source == "combined":
            if args.unlabeled != "skip":
                ap.error("combined mode always masks missing decisions")
            if args.cmd == "train" and (args.train_split, args.val_split) != ("train", "val"):
                ap.error("combined training requires train and val splits")
            if args.cmd == "check" and args.split != "train":
                ap.error("use --split train for a combined training check")
    {"train": cmd_train, "eval": cmd_eval, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
