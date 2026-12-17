"""Regenerate figures from the study dictionary without retraining."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot(r, out):
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    for names, ax, title in [
        (["entropy", "negative_margin", "answer_surprisal", "web_logprob",
          "answer_first_entropy", "draft_surprisal"], axes[0], "Confidence scores"),
        (["logistic", "mlp", "lora_dataset", "lora_model", "oracle"], axes[1], "Learned policies and upper bound")
    ]:
        ax.set(title=title, xlabel="Questions searched (%)", ylabel="Correct responses (%)")
        for k in ["random"] + names:
            curve = r["matched"][k]
            ax.plot([100*m["search"] for m in curve], [100*m["accuracy"] for m in curve],
                    "--" if k in ("random", "oracle") else "-", label=k.replace("_", " "))
        ax.grid(alpha=.18)
        ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Same base answers and passages  |  2,000 test questions", weight="bold")
    fig.savefig(out / "budgets.png", dpi=170)
    plt.close(fig)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for head, d in r["models"][r["selected"]]["test"].items():
        bins = d["bins"]
        ax.scatter([x["predicted"] for x in bins], [x["observed"] for x in bins],
                   s=[10 + 3*x["n"]**.5 for x in bins], label=head, alpha=.8)
    ax.plot([0, 1], [0, 1], "--", color=".6")
    ax.set(title="Calibration by probability bin", xlabel="Predicted correctness", ylabel="Observed correctness")
    ax.legend(frameon=False)
    ab = r["abstention"]
    bx.plot([c["coverage"] for c in ab["curve"]], [c["risk"] for c in ab["curve"]], color="#06736a")
    for name in ("analytic", "tuned", "no_abstention"):
        m = ab[name]
        if m["coverage"]:
            bx.scatter(m["coverage"], 1-m["selective_accuracy"], label=name.replace("_", " "), zorder=3)
    bx.set(title="Risk among answered questions", xlabel="Coverage", ylabel="Selective error rate")
    bx.legend(frameon=False)
    fig.savefig(out / "selective.png", dpi=170)
    plt.close(fig)
