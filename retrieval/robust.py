"""Paired decision sensitivity on untouched test questions and generated arithmetic."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import torch

from form_test import arithmetic, chat
from finetune_lora import decision_probs, load_adapter, load_model
from label_with_model import MODEL_NAME
from .data import load, text_features, REVISION
from .value import fit, predict
from .cost import delta


def paraphrase(q):
    # Only used for the two known templates in form_test.arithmetic.
    expr = re.sub(r"^(What is|How much is) ", "", q).rstrip("?")
    return f"Calculate {expr}."


def compare(pairs, score, cutoff):
    """Pair before scoring, then report direction as well as total disagreement."""
    original, variant = zip(*pairs, strict=True)
    a, b = np.split(np.asarray(score(original + variant)), 2)
    if not np.isfinite([a, b]).all() or a.shape != (len(pairs),):
        raise ValueError("invalid paired scores")
    old, new = a > cutoff, b > cutoff
    return dict(n=len(a), original_search=float(old.mean()), variant_search=float(new.mean()),
                flips=int((old != new).sum()), flip_rate=float((old != new).mean()),
                to_search=int((~old & new).sum()), to_direct=int((old & ~new).sum()),
                mean_score_change=float((b - a).mean()))


def pairs(test):
    groups = {"factual_chat": [], "gsm8k_chat": [], "arithmetic_chat": [], "arithmetic_paraphrase": []}
    for key, q, src in zip(test.ids, test.questions, test.source, strict=True):
        group = "gsm8k_chat" if src == "gsm8k" else "factual_chat"
        groups[group].append((q, chat(q, key)))
    for row in arithmetic(500, 0):
        q = row["question"]
        groups["arithmetic_chat"].append((q, chat(q, row["id"])))
        groups["arithmetic_paraphrase"].append((q, paraphrase(q)))
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, help="On GPU use this adapter instead of the CPU text ablation")
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()
    torch.set_num_threads(1)
    train, val, test = load()
    if args.adapter:
        args.model, args.device, args.dtype = MODEL_NAME, "cuda", "auto"
        args.batch_tokens, args.max_batch_size = 4096, 32
        lm = load_model(args)
        wrappers, config = load_adapter(lm, args.adapter)
        for w in wrappers.values():
            w.eval()
        def score(qs):
            return decision_probs(lm, qs, args)
        cutoff = .5
        info = dict(policy="adapter", config=config)
    else:
        # Recompute all features of this ablation after each intervention.
        tr, va = (replace(s, x=np.array([text_features(q) for q in s.questions])) for s in (train, val))
        model = fit(tr, va, "logistic", 17)
        def score(qs):
            return delta(predict(model, np.array([text_features(q) for q in qs])))
        cutoff = .05
        info = dict(policy="text_only_logistic_delta", seed=17, config=model["info"])
    results = {k: compare(ps, score, cutoff) for k, ps in pairs(test).items()}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(**info, cutoff=cutoff, pairs=results), indent=2, allow_nan=False) + "\n")
    print(results)


if __name__ == "__main__":
    main()
