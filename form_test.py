#!/usr/bin/env python3
"""Step 5: does the router follow the content of a question, or only its form?

Builds a 2x2 test set and asks the original model and each fine-tuned router whether to search:

                      question format                        chat format
    factual           the 1,500 factual test questions       the same questions inside a chat sentence
    not factual       simple arithmetic ("What is 7 + 5?")   the same arithmetic inside the same chat sentences

plus two references from the test split that need no search: GSM8K word problems and Dolly/SmolTalk instructions.
A router that follows the content searches both factual cells equally often and neither arithmetic cell.
Only the decision token is scored, so there are no Wikipedia lookups. The arithmetic is also answered without
search, to check that the model can do it on its own.

Usage (on a GPU, from the folder with finetune_lora.py, after the two lora runs):
    python form_test.py --adapters lora_dataset lora_model
Writes form_test/form_test.json and form_test/rows.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from finetune_lora import auroc, decision_probs, detach_lora, load_adapter, load_model, question_prompt
from label_with_model import (
    ANSWER_CUE,
    ANSWER_MAX_NEW,
    MODEL_NAME,
    Q_OPEN,
    format_question,
    grade_number,
    read_jsonl,
    run_batched,
)

FACTUAL = ("popqa", "nq_open", "trivia_qa")
INSTRUCTIONS = ("dolly", "smoltalk")
# The same chat sentences wrap the factual questions and the arithmetic, so the two rows differ only in content.
CHAT = (
    "Hey, quick question: {q}",
    "Hi! I was wondering about something. {q}",
    "Can you help me with this? {q} Thanks!",
    "I'm settling a bet with a friend. {q}",
    "My friend asked me this and I wasn't sure. {q}",
    "I need this for something I'm writing. {q} Please keep it short.",
    "Answer the following question. {q}",
    "Please help me out: {q}",
)
CELLS = (
    ("factual/question", "factual, question format"),
    ("factual/chat", "factual, chat format"),
    ("arith/question", "arithmetic, question format"),
    ("arith/chat", "arithmetic, chat format"),
    ("gsm8k", "GSM8K word problems (reference)"),
    ("instructions", "Dolly + SmolTalk (reference)"),
)
OUTCOMES = (
    ("search_fixes_it", "search fixes it"),
    ("both_wrong", "wrong both ways"),
    ("knows_it", "model knows it"),
    ("knows_it_search_hurts", "search hurts"),
)


def chat(q: str, key: str) -> str:
    """Wrap a question in one of the chat sentences, picked by its id (the same every run)."""
    return CHAT[zlib.crc32(key.encode()) % len(CHAT)].format(q=q)


def arithmetic(n: int, seed: int) -> list[dict]:
    """Short arithmetic questions with exact integer answers: no world knowledge needed."""
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        op = rng.choice("+-*/")
        if op == "+":
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            expr, ans = rng.choice(("{a} + {b}", "{a} plus {b}")), a + b
        elif op == "-":
            a, b = sorted((rng.randint(2, 99), rng.randint(2, 99)), reverse=True)
            expr, ans = rng.choice(("{a} - {b}", "{a} minus {b}")), a - b
        elif op == "*":
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            expr, ans = rng.choice(("{a} times {b}", "{a} multiplied by {b}")), a * b
        else:
            b, ans = rng.randint(2, 12), rng.randint(2, 12)
            a, expr = b * ans, rng.choice(("{a} divided by {b}", "{a} / {b}"))
        q = rng.choice(("What is {e}?", "How much is {e}?")).format(e=expr.format(a=a, b=b))
        if q not in seen:
            seen.add(q)
            out.append({"id": f"arith-{len(out)}", "question": q, "answer": str(ans)})
    return out


def build_items(args) -> list[dict]:
    data = read_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
    lpath = Path(args.labels_dir) / f"{args.split}.jsonl"
    labels = {r["id"]: r for r in read_jsonl(lpath)} if lpath.exists() else {}
    items = []
    for d in data:
        q = format_question(d)
        lab = labels.get(d["id"], {})
        extra = {"label_model": lab.get("label"), "outcome": lab.get("outcome")}
        if d["source"] in FACTUAL:  # appended in pairs: the j-th factual/question and factual/chat are one question
            items.append({"id": d["id"], "cell": "factual/question", "text": q, **extra})
            items.append({"id": d["id"], "cell": "factual/chat", "text": chat(q, d["id"]), **extra})
        elif d["source"] == "gsm8k":
            items.append({"id": d["id"], "cell": "gsm8k", "text": q, **extra})
        elif d["source"] in INSTRUCTIONS:
            items.append({"id": d["id"], "cell": "instructions", "text": q, **extra})
    for a in arithmetic(args.n_arith, args.seed):
        items.append({"id": a["id"], "cell": "arith/question", "text": a["question"], "answer": a["answer"]})
        items.append({"id": a["id"], "cell": "arith/chat", "text": chat(a["question"], a["id"]), "answer": a["answer"]})
    return items


@torch.inference_mode()
def answer_without_search(lm, questions, args) -> list[str]:
    ban = [lm.special[Q_OPEN]]
    gen = lambda b: lm.generate(b, ANSWER_MAX_NEW, lm.eos_id, banned=ban)  # noqa: E731
    ids = [lm.encode(question_prompt(q) + ANSWER_CUE) for q in questions]
    outs = run_batched(gen, ids, [len(x) for x in ids], args.batch_tokens, args.max_batch_size)
    return [lm.answer_from(g)["answer"] for g in outs]


def pct(x):
    return "    -" if x is None else f"{100 * x:5.1f}"


def num(x):
    return "  -  " if x is None else f"{x:.3f}"


def summarize(items, routers, answers):
    by_cell = {k: [i for i, it in enumerate(items) if it["cell"] == k] for k, _ in CELLS}
    fq, fc = by_cell["factual/question"], by_cell["factual/chat"]
    labelled = [j for j in range(len(fq)) if items[fq[j]]["label_model"] is not None]
    y = [items[fq[j]]["label_model"] == 1 for j in labelled]
    arith = by_cell["arith/question"]
    out = {}
    for name, ps in routers.items():
        ps = np.asarray(ps, float)
        dec = ps > 0.5
        r = {
            "search_rate": {k: float(dec[ix].mean()) if ix else None for k, ix in by_cell.items()},
            "mean_p_search": {k: float(ps[ix].mean()) if ix else None for k, ix in by_cell.items()},
            "auroc_within_factual": {
                "question": auroc(ps[[fq[j] for j in labelled]], y) if labelled else None,
                "chat": auroc(ps[[fc[j] for j in labelled]], y) if labelled else None,
            },
            "same_decision_both_formats": float((dec[fq] == dec[fc]).mean()) if fq else None,
            "search_rate_by_outcome": {},
        }
        for fmt, ix in (("question", fq), ("chat", fc)):
            r["search_rate_by_outcome"][fmt] = {}
            for o, _ in OUTCOMES:
                sel = [i for i in ix if items[i]["outcome"] == o]
                r["search_rate_by_outcome"][fmt][o] = float(dec[sel].mean()) if sel else None
        ok = [grade_number(a, [items[i]["answer"]])[0] for a, i in zip(answers[name], arith)]
        r["arithmetic_correct_without_search"] = float(np.mean(ok)) if ok else None
        out[name] = r
    return out, {k: len(ix) for k, ix in by_cell.items()}, len(labelled)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapters", nargs="+", default=["lora_dataset", "lora_model"],
                    help="adapter.pt files or the folders that contain them")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="form_test")
    ap.add_argument("--n-arith", type=int, default=500, help="arithmetic questions to generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--max-batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    items = build_items(args)
    texts = [it["text"] for it in items]
    arith_q = [it["text"] for it in items if it["cell"] == "arith/question"]
    counts = Counter(it["cell"] for it in items)
    print("form test: " + ", ".join(f"{label} {counts[k]}" for k, label in CELLS), flush=True)
    examples = {it["cell"]: it["text"] for it in items}
    for k, label in CELLS:
        if k in examples:
            print(f"   e.g. {label}: {examples[k][:110]!r}")

    lm = load_model(args)
    routers, answers = {}, {}
    print("[original model] scoring ...", flush=True)
    routers["original model"] = decision_probs(lm, texts, args)
    answers["original model"] = answer_without_search(lm, arith_q, args)
    for a in args.adapters:
        path = Path(a) / "adapter.pt" if Path(a).is_dir() else Path(a)
        wrappers, cfg = load_adapter(lm, path)
        for w in wrappers.values():
            w.eval()
        name = f"{cfg.get('label_source', path.parent.name)} labels"
        if name in routers:
            name += f" ({path.parent.name})"
        print(f"[{name}] scoring with {path} ...", flush=True)
        routers[name] = decision_probs(lm, texts, args)
        answers[name] = answer_without_search(lm, arith_q, args)
        detach_lora(lm, wrappers, list(wrappers))

    summary, n_cells, n_labelled = summarize(items, routers, answers)
    names = list(routers)
    print("\n% of questions each router decides to search (P(search) > 0.5)")
    hdr = f"{'':<34}{'n':>6}" + "".join(f"{n:>17}" for n in names)
    print(hdr + "\n" + "-" * len(hdr))
    for k, label in CELLS:
        print(f"{label:<34}{n_cells[k]:>6}" + "".join(f"{pct(summary[n]['search_rate'][k]):>17}" for n in names))
    print(f"\nfactual questions, question format -> chat format (AUROC vs the model labels, n={n_labelled}):")
    for n in names:
        s = summary[n]
        print(f"   {n:<16} AUROC {num(s['auroc_within_factual']['question'])} -> {num(s['auroc_within_factual']['chat'])}"
              f"   same decision in both formats: {pct(s['same_decision_both_formats']).strip()}%")
    print("% searched by labeling outcome, question -> chat format:")
    for n in names:
        q, c = summary[n]["search_rate_by_outcome"]["question"], summary[n]["search_rate_by_outcome"]["chat"]
        print(f"   {n:<16} " + ",  ".join(f"{label} {pct(q[o]).strip()} -> {pct(c[o]).strip()}" for o, label in OUTCOMES))
    print("arithmetic answered correctly without search: "
          + ", ".join(f"{n} {pct(summary[n]['arithmetic_correct_without_search']).strip()}%" for n in names))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"config": vars(args), "chat_sentences": list(CHAT), "n": n_cells, "n_factual_labelled": n_labelled,
              "routers": summary}
    (out / "form_test.json").write_text(json.dumps(result, indent=2))
    arith_answers = {n: iter(answers[n]) for n in names}
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            row = dict(it, p_search={n: routers[n][i] for n in names})
            if it["cell"] == "arith/question":
                row["answer_without_search"] = {n: next(arith_answers[n]) for n in names}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {out / 'form_test.json'} and {out / 'rows.jsonl'}")


if __name__ == "__main__":
    main()
