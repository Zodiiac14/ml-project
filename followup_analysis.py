"""Follow-up analysis for the mentor's comments (no retraining needed).

1. Factual AUROC per dataset (PopQA, NQ-Open, TriviaQA), with bootstrap 95% intervals.
2. Confidence baseline from the original model: its own search-token probability
   (two-shot prompt, stored in labels/test.jsonl), used as a router score.
   Reported as factual AUROC and as accuracy vs search budget on the original
   model's answers (the "shared answers" replay of Fig. 2b).

Routers whose per-question p_search is available locally are included
(lora_dataset, lora_model). Pass more with --router name=path/to/eval_test_rows.jsonl,
e.g. --router combined=.rcp/results/<run>/combined/eval_test_rows.jsonl

Usage: python followup_analysis.py [--router name=path ...] [--out results/followup]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

FACTUAL = ["popqa", "nq_open", "trivia_qa"]
GRADABLE = FACTUAL + ["gsm8k"]
BUDGETS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    starts = np.cumsum(cnt) - cnt
    ranks = (starts + (cnt + 1) / 2)[inv]
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_auroc(scores, labels, n_boot, rng):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    stats = []
    n = len(labels)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = auroc(scores[idx], labels[idx])
        if not math.isnan(a):
            stats.append(a)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def budget_curve(score, correct_direct, correct_search, seed=0):
    """Accuracy when the top-k share of questions by score is searched (ties broken by a fixed seed)."""
    rng = np.random.default_rng(seed)
    n = len(score)
    perm = rng.permutation(n)
    order = perm[np.argsort(-np.asarray(score)[perm], kind="mergesort")]
    out = {}
    for b in BUDGETS:
        k = int(round(b * n))
        searched = np.zeros(n, dtype=bool)
        searched[order[:k]] = True
        acc = np.where(searched, correct_search, correct_direct).mean()
        out[b] = float(acc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("labels/test.jsonl"))
    ap.add_argument("--router", action="append", default=[],
                    help="name=path to an eval_test_rows.jsonl with per-question p_search")
    ap.add_argument("--out", type=Path, default=Path("results/followup"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    lab = {r["id"]: r for r in rows(args.labels)}
    ids = [i for i, r in lab.items() if r["source"] in GRADABLE]
    src = np.array([lab[i]["source"] for i in ids])
    y = np.array([-1 if lab[i]["label"] is None else int(lab[i]["label"]) for i in ids])
    c_dir = np.array([bool(lab[i]["no_search"]["correct"]) for i in ids])
    c_sea = np.array([bool(lab[i]["search"]["correct"]) for i in ids])

    # Router scores. Base model: log P(<WEB_QUERY>) - log P(Answer), two-shot prompt from labeling.
    scores = {}
    rf = [lab[i]["router_features"] for i in ids]
    scores["original_model_psearch"] = np.array(
        [math.log(max(f["p_web_query"], 1e-45)) - math.log(max(f["p_answer"], 1e-45)) for f in rf])
    scores["entropy_first_answer_token"] = np.array([lab[i]["no_search"]["first_token_entropy"] for i in ids])

    routers = {"dataset": Path("lora_dataset/eval_test_rows.jsonl"),
               "model": Path("lora_model/eval_test_rows.jsonl")}
    for spec in args.router:
        name, path = spec.split("=", 1)
        routers[name] = Path(path)
    for name, path in routers.items():
        if not path.exists():
            print(f"skipping {name}: {path} not found")
            continue
        ev = {r["id"]: r for r in rows(path)}
        scores[name] = np.array([ev[i]["p_search"] for i in ids])

    rng = np.random.default_rng(0)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Factual AUROC per dataset.
    auc_rows = []
    for name, s in scores.items():
        for group in FACTUAL + ["all_factual"]:
            mask = (y >= 0) & (np.isin(src, FACTUAL) if group == "all_factual" else (src == group))
            a = auroc(s[mask], y[mask])
            lo, hi = bootstrap_auroc(s[mask], y[mask], args.n_boot, rng)
            auc_rows.append({"router": name, "dataset": group, "n": int(mask.sum()),
                             "positives": int(y[mask].sum()), "auroc": round(a, 4),
                             "lo": round(lo, 4), "hi": round(hi, 4)})
    with open(args.out / "auroc_per_dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(auc_rows[0]))
        w.writeheader()
        w.writerows(auc_rows)

    # 2. Accuracy vs budget on the original model's answers (shared answers).
    curves = {name: budget_curve(s, c_dir, c_sea) for name, s in scores.items()}
    curves["random"] = {b: float(np.mean([budget_curve(np.random.default_rng(k).random(len(ids)),
                                                          c_dir, c_sea, seed=k)[b] for k in range(200)]))
                        for b in BUDGETS}
    curves["oracle"] = budget_curve((~c_dir & c_sea).astype(float) - (c_dir & ~c_sea), c_dir, c_sea)
    with open(args.out / "budget_shared_answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["router"] + [f"{int(b*100)}%" for b in BUDGETS])
        for name, cur in curves.items():
            w.writerow([name] + [round(100 * cur[b], 2) for b in BUDGETS])

    # Print a readable summary.
    print("\nFactual AUROC (95% bootstrap CI), labeled test questions")
    for r in auc_rows:
        print(f"  {r['router']:<28} {r['dataset']:<12} n={r['n']:<4} {r['auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
    print("\nAccuracy (%) on the original model's answers at search budget")
    show = [0.25, 0.5, 0.75]
    print("  " + " " * 28 + "".join(f"{int(b*100):>8}%" for b in show))
    for name, cur in curves.items():
        print(f"  {name:<28}" + "".join(f"{100*cur[b]:>9.2f}" for b in show))
    print(f"\nWrote {args.out}/auroc_per_dataset.csv and {args.out}/budget_shared_answers.csv")


if __name__ == "__main__":
    main()
