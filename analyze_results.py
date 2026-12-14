#!/usr/bin/env python3
"""Step 4: analyse the LoRA runs (lora_dataset/, lora_model/) on the test split.

Run it from the folder that holds data/, labels/ and lora_*/ (copied from ~/querylm on RCP):

    python analyze_results.py

Reads   data/test.jsonl, labels/test.jsonl, lora_<source>/eval_test.json and eval_test_rows.jsonl,
        and form_test/form_test.json if form_test.py has been run
Prints  the results table, decision AUROC (overall and within the factual datasets), how often each
        router searches per labeling outcome, and the PopQA popularity comparison
Writes  figures/gain_kept_vs_searched.{png,pdf}, figures/search_rate_by_outcome.{png,pdf},
        and figures/form_vs_content.{png,pdf} when the form test results are there

"Factual" = PopQA, NQ-Open, TriviaQA. Outcomes (knows it / search fixes it / ...) come from the labeling
run (original model, few-shot); "gain kept" uses each run's own answers:
    gain kept = (accuracy of the policy - accuracy never searching) / (accuracy always searching - never)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FACTUAL = ("popqa", "nq_open", "trivia_qa")
RUNS = {"model": "Model labels", "dataset": "Dataset labels"}
FORM_CELLS = [  # (cell in form_test/form_test.json, label in the figure)
    ("factual/question", "Factual, question"),
    ("factual/chat", "Factual, chat"),
    ("arith/question", "Arithmetic, question"),
    ("arith/chat", "Arithmetic, chat"),
    ("gsm8k", "GSM8K (ref.)"),
    ("instructions", "Dolly/SmolTalk (ref.)"),
]
OUTCOMES = [  # (key in labels/*.jsonl, label in the figure)
    ("search_fixes_it", "Search fixes it"),
    ("both_wrong", "Wrong both ways"),
    ("knows_it", "Model knows it"),
    ("knows_it_search_hurts", "Search hurts"),
]
# reference chart palette (light mode): categorical slots 1-2, inks, grid
C = {"model": "#257de0", "dataset": "#f47230", "ink": "#191919", "ink2": "#666666",
     "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def auroc(scores, labels):
    """P(random positive scores higher than random negative), ties count half."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return float("nan")
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def accuracy_by_budget(score, ok_ns, ok_s, seed=0):
    """Accuracy when the k highest-scored questions are searched, for k = 0..n (ties in random order)."""
    n = len(score)
    tie = np.random.default_rng(seed).random(n)
    order = np.lexsort((tie, -np.asarray(score, float)))
    gain = (ok_s.astype(int) - ok_ns.astype(int))[order]
    return (ok_ns.sum() + np.concatenate([[0], np.cumsum(gain)])) / n


def pct(x):
    return "   -" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:5.1f}"


def load(root: Path):
    labels = {r["id"]: r for r in read_jsonl(root / "labels/test.jsonl")}
    data = {r["id"]: r for r in read_jsonl(root / "data/test.jsonl")}
    runs = {}
    for key in RUNS:
        d = root / f"lora_{key}"
        if (d / "eval_test_rows.jsonl").exists():
            runs[key] = {
                "summary": json.loads((d / "eval_test.json").read_text()),
                "rows": {r["id"]: r for r in read_jsonl(d / "eval_test_rows.jsonl")},
            }
    if not runs:
        raise SystemExit("no lora_*/eval_test_rows.jsonl found: run this from the folder with the results")
    return labels, data, runs


def main():
    root = Path(".")
    labels, data, runs = load(root)

    print("\n=== End-to-end, 2,000 gradable test questions (PopQA, NQ, TriviaQA, GSM8K); each run uses its own answers")
    print(f"{'method':<32}" + "".join(f"{RUNS[k] + ' search/acc %':>28}" for k in runs))
    methods = next(iter(runs.values()))["summary"]["methods"]
    for m in methods:
        cells = []
        for k in runs:
            v = runs[k]["summary"]["methods"][m]
            cells.append(f"{pct(v['search_rate'])} / {pct(v['accuracy'])}")
        print(f"{m:<32}" + "".join(f"{c:>28}" for c in cells))

    print("\n=== Decision AUROC")
    for k, run in runs.items():
        rows = run["rows"]
        fact = [i for i, r in rows.items() if r["source"] in FACTUAL and r["label_model"] is not None]
        within = auroc([rows[i]["p_search"] for i in fact], [rows[i]["label_model"] == 1 for i in fact])
        base = auroc([rows[i]["p_search_base"] for i in fact], [rows[i]["label_model"] == 1 for i in fact])
        per = {s: auroc([rows[i]["p_search"] for i in fact if rows[i]["source"] == s],
                        [rows[i]["label_model"] == 1 for i in fact if rows[i]["source"] == s]) for s in FACTUAL}
        print(f"{RUNS[k]:<15} vs dataset labels {run['summary']['decision_auroc_vs_dataset_labels']:.3f}   "
              f"vs model labels {run['summary']['decision_auroc_vs_model_labels']:.3f}   "
              f"within factual {within:.3f} (n={len(fact)}; "
              + ", ".join(f"{s} {v:.3f}" for s, v in per.items()) + f")   original model {base:.3f}")

    print("\n=== Share of questions each router searches, by labeling outcome (factual test questions)")
    print(f"{'outcome':<22}{'n':>6}" + "".join(f"{RUNS[k]:>17}" for k in runs))
    by_outcome = {}
    for key, name in OUTCOMES:
        ids = [i for i, l in labels.items() if l["source"] in FACTUAL and l["outcome"] == key]
        by_outcome[key] = {k: float(np.mean([runs[k]["rows"][i]["decides_search"] for i in ids])) for k in runs}
        by_outcome[key]["n"] = len(ids)
        print(f"{name:<22}{len(ids):>6}" + "".join(f"{pct(by_outcome[key][k]):>17}" for k in runs))

    print("\n=== Factual questions (n=1,500): accuracy when searching fewer of them; each run's own answers")
    curves = {}
    for k, run in runs.items():
        rows = run["rows"]
        ids = [i for i, r in rows.items() if r["source"] in FACTUAL and "correct_no_search" in r]
        ns = np.array([rows[i]["correct_no_search"] for i in ids])
        s = np.array([rows[i]["correct_search"] for i in ids])
        acc = accuracy_by_budget([rows[i]["p_search"] for i in ids], ns, s)
        lo, hi = ns.mean(), s.mean()
        kept = (acc - lo) / (hi - lo)
        dec = np.array([rows[i]["decides_search"] for i in ids])
        a_dec = np.where(dec, s, ns).mean()
        curves[k] = {"x": np.arange(len(ids) + 1) / len(ids), "kept": kept,
                     "point": (dec.mean(), (a_dec - lo) / (hi - lo))}
        print(f"{RUNS[k]:<15} never {pct(lo)}  always {pct(hi)}  best possible {pct((ns | s).mean())}  |  "
              f"own decisions: search {pct(dec.mean())}, accuracy {pct(a_dec)} "
              f"(random at that rate {pct(lo + dec.mean() * (hi - lo))}), gain kept {pct(curves[k]['point'][1])}")
        marks = [0.5, 0.6, 0.7, 0.8, 0.9]
        print("               gain kept when searching " + ", ".join(
            f"{int(100 * m)}%: {pct(kept[int(round(m * len(ids)))]).strip()}%" for m in marks))

    if "model" in runs:
        print("\n=== PopQA: router vs entity popularity (Wikipedia page views of the subject)")
        rows = runs["model"]["rows"]
        P = [i for i, r in rows.items() if r["source"] == "popqa"]
        lab = [i for i in P if rows[i]["label_model"] is not None]
        y = [rows[i]["label_model"] == 1 for i in lab]
        print(f"AUROC vs model labels (n={len(lab)}): router {auroc([rows[i]['p_search'] for i in lab], y):.3f}, "
              f"popularity rule (search if rare) {auroc([-data[i]['meta']['s_pop'] for i in lab], y):.3f}")
        pop = np.array([data[i]["meta"]["s_pop"] for i in P], float)
        edges = np.quantile(pop, [0, 0.2, 0.4, 0.6, 0.8, 1])
        b = np.digitize(pop, edges[1:-1])
        ns = np.array([rows[i]["correct_no_search"] for i in P])
        dec = np.array([rows[i]["decides_search"] for i in P])
        for q in range(5):
            m = b == q
            print(f"  popularity quintile {q + 1} (views {edges[q]:>9,.0f} - {edges[q + 1]:>9,.0f}): "
                  f"router searches {pct(dec[m].mean())}%, correct without search {pct(ns[m].mean())}%")

    form = None
    if (root / "form_test/form_test.json").exists():
        form = json.loads((root / "form_test/form_test.json").read_text())
        print("\n=== Form test: % of questions each router searches (P(search) > 0.5)")
        names = list(form["routers"])
        print(f"{'':<30}{'n':>6}" + "".join(f"{n:>17}" for n in names))
        for cell, label in FORM_CELLS:
            print(f"{label:<30}{form['n'][cell]:>6}"
                  + "".join(f"{pct(form['routers'][n]['search_rate'][cell]):>17}" for n in names))
        for n in names:
            a = form["routers"][n]["auroc_within_factual"]
            print(f"{n:<16} AUROC within factual, question -> chat format: "
                  f"{a['question'] if a['question'] is None else round(a['question'], 3)} -> "
                  f"{a['chat'] if a['chat'] is None else round(a['chat'], 3)}")

    plot(curves, by_outcome, runs, form, root / "figures")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C["axis"])
    ax.tick_params(colors=C["ink2"], labelsize=9, length=0, pad=6)
    ax.set_axisbelow(True)


def grouped_hbars(path_stem: Path, rows, keys, title, subtitle, xlabel, dpi=200):
    """Horizontal bars, one group per row: rows = [(label, {key: fraction or None})], one bar per key."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    height = 1.35 + 0.62 * len(rows)
    fig, ax = plt.subplots(figsize=(6.4, height), dpi=dpi)
    fig.subplots_adjust(left=0.235, right=0.95, top=1 - 0.78 / height, bottom=0.55 / height)
    style_axes(ax)
    ax.grid(axis="x", color=C["grid"], linewidth=0.8)
    ax.spines["left"].set_visible(False)
    slot, gap_px = 0.72 / len(keys), 2
    ax.set_xlim(0, 112)
    ax.set_ylim(len(rows) - 0.35, -0.65)
    fig.canvas.draw()
    p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
    px_x, px_y = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    gap, r_x, r_y = gap_px / px_y, 4 / px_x, 4 / px_y
    for gi, (_, values) in enumerate(rows):
        for bi, k in enumerate(keys):
            if values.get(k) is None:
                continue
            v = 100 * values[k]
            y0 = gi - 0.36 + bi * slot + gap / 2
            h = slot - gap
            if v >= 0.5:
                ax.add_patch(FancyBboxPatch((0, y0), v, h, boxstyle=f"round,pad=0,rounding_size={r_x}",
                                            mutation_aspect=r_y / r_x, facecolor=C[k], edgecolor="none"))
                ax.add_patch(Rectangle((0, y0), min(v, r_x), h, facecolor=C[k], edgecolor="none"))
            ax.text(v + 1.5, y0 + h / 2, f"{v:.0f}%", va="center", ha="left", fontsize=9, color=C["ink"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows], color=C["ink"], linespacing=1.4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(xlabel)
    handles = [Rectangle((0, 0), 1, 1, facecolor=C[k]) for k in keys]
    ax.legend(handles, [f"{RUNS[k]} router" for k in keys], loc="lower center", bbox_to_anchor=(0.36, 1.0),
              ncol=len(keys), frameon=False, fontsize=9, labelcolor=C["ink"])
    fig.text(0.02, 1 - 0.23 / height, title, fontsize=12, color=C["ink"])
    fig.text(0.02, 1 - 0.40 / height, subtitle, fontsize=9, color=C["ink2"])
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=dpi, facecolor=C["surface"])
    plt.close(fig)


def plot(curves, by_outcome, runs, form, out: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed: no figures)")
        return
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": C["ink"],
                         "axes.labelcolor": C["ink2"], "svg.fonttype": "none", "pdf.fonttype": 42})
    dpi = 200

    # 1) share of the search gain kept vs share of factual questions searched
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=dpi)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.81, bottom=0.12)
    style_axes(ax)
    ax.grid(color=C["grid"], linewidth=0.8)
    ax.plot([0, 100], [0, 100], color=C["ink2"], linewidth=1.2, linestyle=(0, (4, 3)), label="Random choice")
    for k in ("model", "dataset"):
        if k not in curves:
            continue
        c = curves[k]
        ax.plot(100 * c["x"], 100 * c["kept"], color=C[k], linewidth=2, label=f"{RUNS[k]} router")
    for k in ("model", "dataset"):
        if k in curves:
            px, py = curves[k]["point"]
            ax.plot(100 * px, 100 * py, "o", markersize=8, color=C[k], markeredgecolor=C["surface"],
                    markeredgewidth=1.5, zorder=5)
    ax.plot([], [], "o", markersize=8, color=C["ink2"], markeredgecolor=C["surface"], label="Default decision (p > 0.5)")
    if "model" in curves:
        px, py = curves["model"]["point"]
        ax.annotate(f"searches {100 * px:.0f}% of factual questions, keeps {100 * py:.0f}% of the gain",
                    xy=(100 * px, 100 * py), xytext=(97, 110), ha="right", va="center", fontsize=9,
                    color=C["ink"], arrowprops=dict(arrowstyle="-", color=C["ink2"], linewidth=0.8, shrinkB=6))
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Factual questions searched (%), in order of the router's P(search)")
    ax.set_ylabel("Accuracy gain from search kept (%)")
    fig.text(0.11, 0.945, "How much of the search gain each router keeps", fontsize=12, color=C["ink"])
    fig.text(0.11, 0.905, "1,500 factual test questions (PopQA, NQ, TriviaQA), each run with its own answers.",
             fontsize=9, color=C["ink2"])
    fig.text(0.11, 0.870, "100% = as accurate as always searching, 0% = as accurate as never searching.",
             fontsize=9, color=C["ink2"])
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=9, labelcolor=C["ink"])
    for ext in ("png", "pdf"):
        fig.savefig(out / f"gain_kept_vs_searched.{ext}", dpi=dpi, facecolor=C["surface"])
    plt.close(fig)

    # 2) how often each router searches, per outcome of the labeling run
    keys = [k for k in ("model", "dataset") if k in runs]
    grouped_hbars(out / "search_rate_by_outcome",
                  [(f"{name}\nn = {by_outcome[key]['n']:,}", by_outcome[key]) for key, name in OUTCOMES], keys,
                  "What each router learned about the model",
                  "Factual test questions grouped by how the original model did with and without search",
                  "Questions the router decides to search (%)", dpi)

    # 3) form test: the same questions in two formats
    if form is not None:
        to_key = {"model labels": "model", "dataset labels": "dataset"}
        fkeys = [k for n, k in to_key.items() if n in form["routers"]]
        rows = [(f"{label}\nn = {form['n'][cell]:,}",
                 {to_key[n]: form["routers"][n]["search_rate"][cell] for n in to_key if n in form["routers"]})
                for cell, label in FORM_CELLS]
        grouped_hbars(out / "form_vs_content", rows, fkeys, "Does the router follow the content or the form?",
                      "Following content means: both factual rows high, both arithmetic rows low",
                      "Questions the router decides to search (%)", dpi)
    print(f"\nwrote figures to {out}/ (png for viewing, pdf for LaTeX)")


if __name__ == "__main__":
    main()
