"""Reproduce the offline CPU experiments. Run from repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import abstention, confidence, cost, value
from .data import load, FEATURES
from .plots import plot


def study(args):
    torch.set_num_threads(1)
    seed, penalty = args.seed, args.penalty
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    splits = load()
    train, val, test = splits
    if args.hidden:
        from .hidden import aligned
        for s in splits:
            s.x = np.column_stack([s.x, aligned(s, args.hidden)])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(features=FEATURES, n_features=train.x.shape[1], torch=str(torch.__version__), numpy=np.__version__)
    r = dict(config=config, counts={s.name: len(s.ids) for s in splits})
    fitted = {k: value.fit(train, val, k, seed) for k in ("logistic", "mlp")}
    chosen = min(fitted, key=lambda k: fitted[k]["info"]["val_bce"])
    r["selected"] = chosen
    r["models"] = {}
    for k, f in fitted.items():
        torch.save(f, out / f"{k}.pt")
        r["models"][k] = dict(f["info"])
    # Selection is frozen. Neither test outcomes nor LoRA results enter fitting.
    r["historical"], lora = confidence.historical(Path("."), test)
    r["confidence"], scores = confidence.evaluate(val, test, lora, penalty, seed)
    penalties = sorted(set(args.penalties + [penalty]))
    for k, f in fitted.items():
        pv, pt = value.predict(f, val.x), value.predict(f, test.x)
        scores[k] = cost.delta(pt)
        model = r["models"][k]
        model["test"] = value.diagnostics(pt, test.y)
        model["uncalibrated"] = value.diagnostics(value.predict(f, test.x, False), test.y)
        model["cost"] = cost.sweep(val, test, pv, pt, penalties, args.budget, seed)
        if k == chosen:
            r["abstention"] = abstention.evaluate(val, test, pv, pt, penalty, args.abstain)
            with (out / "predictions.jsonl").open("w") as stream:
                for i, key in enumerate(test.ids):
                    print(json.dumps(dict(id=key, p0=pt[i, 0], p1=pt[i, 1])), file=stream)
    budgets = sorted(set([i/20 for i in range(21)] + [args.budget] +
                         [v["search"] for v in r["historical"].values()]))
    r["matched"] = cost.matched(test, scores, budgets, seed, penalty)
    mask = cost.top(scores[chosen], args.budget, seed)
    r["paired_at_budget"] = {k: cost.paired_ci(test.y, mask, cost.top(v, args.budget, seed), seed)
                             for k, v in scores.items() if k != chosen}
    (out / "results.json").write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    plot(r, out)
    print(f"Selected {chosen} | {r['counts']} | {out}/results.json")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/offline"))
    ap.add_argument("--hidden", type=Path)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--penalty", type=float, default=.05)
    ap.add_argument("--penalties", nargs="+", type=float, default=[0., .01, .025, .05, .1, .2, .5])
    ap.add_argument("--budget", type=float, default=.5)
    ap.add_argument("--abstain", type=float, default=.15)
    args = ap.parse_args(argv)
    if not 0 <= args.budget <= 1 or not np.isfinite(args.abstain):
        ap.error("budget must be in [0,1] and abstention payoff finite")
    if any(x < 0 or not np.isfinite(x) for x in args.penalties + [args.penalty]):
        ap.error("penalties must be finite and non-negative")
    study(args)


if __name__ == "__main__":
    main()
