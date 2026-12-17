"""Consolidated figures for the final report. All plotted points come from the audited runs."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

INK = "#142C42"
GRAY = "#64748B"
COLORS = dict(dataset="#99590D", model="#4763B9", combined="#007D72", ablation="#AD4674",
              feature_mlp="#8A4BAC", feature_logistic="#8E98A6", hidden_mlp="#007D72", hidden_logistic="#C56018")
LABELS = dict(dataset="Dataset LoRA", model="Model LoRA", combined="Combined ×10", ablation="Combined ×1",
              feature_mlp="Feature MLP", feature_logistic="Feature logistic", hidden_mlp="Hidden MLP",
              hidden_logistic="Hidden logistic")


def layout(title, subtitle, width=12, height=5.6):
    fig, axes = plt.subplots(1, 2, figsize=(width,height))
    fig.subplots_adjust(top=.76, bottom=.15, left=.075, right=.98, wspace=.26)
    fig.text(.03,.925,title, weight="bold", fontsize=16, color=INK)
    fig.text(.03,.857,subtitle, fontsize=10, color=GRAY)
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#E2E8F0", lw=.85)
    return fig, axes


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=.22, facecolor="white")
    plt.close(fig)


def render(out, tables, studies, training, settings):
    plt.rcParams.update({"font.size":10,"axes.titleweight":"bold","axes.titlelocation":"left",
                         "axes.titlepad":11,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.edgecolor":"#C4D0D9",
                         "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
    fig, axes = layout("Retrieval budgets change which policy leads",
        "2,000 graded questions   /   Exact search quotas   /   Dots on the left show each adapter’s default decision rule")
    for ax, setting, keys, title in [
        (axes[0],"own",("dataset","model","combined","ablation"),"Each adapter generates its own answers"),
        (axes[1],"shared",("model","feature_logistic","feature_mlp","hidden_logistic","hidden_mlp"),
         "All policies use the same base answers")]:
        grid = tables["matched_"+setting]
        for k in keys:
            ax.plot([100*r["search"] for r in grid], [100*r[k] for r in grid], color=COLORS[k],
                    lw=2.4 if k in ("combined","hidden_mlp") else 1.8, label=LABELS[k],
                    ls="--" if k in ("ablation","feature_logistic","hidden_logistic") else "-")
        if setting == "own":
            for r in tables["adapters"]:
                if r["split"] == "test":
                    ax.scatter(100*r["search"], 100*r["accuracy"], s=68, zorder=4,
                               color=COLORS[r["model"]], edgecolors="white", linewidths=1.4)
        ax.set(xlabel="Questions searched (%)", ylabel="Overall accuracy (%)", title=title,
               xlim=(-1,101), ylim=(11.5,26 if setting == "own" else 23))
        ax.legend(fontsize=8.6, loc="lower right", ncol=2, columnspacing=1)
    save(fig, out/"budgets.png")

    fig, axes = layout("Where the observed frontier improves",
        "Best test accuracy at or below each cap   /   Descriptive comparison only   /   The oracle and abstaining policies are excluded")
    for ax, setting, title in zip(axes, ("own", "shared"), ("Adapter answers · all integer quotas",
                                                          "Base answers · 23 common quotas")):
        if setting == "own":
            methods = settings[setting]
            x = np.arange(len(methods["dataset"]))/(len(methods["dataset"])-1)
            previous = ["model","dataset"]
        else:
            grid = tables["matched_shared"]
            x = np.array([r["search"] for r in grid])
            methods = {m:np.array([r[m] for r in grid]) for m in grid[0] if m not in ("k","search","oracle")}
            previous = [m for m in methods if m not in ("combined","ablation","hidden_mlp","hidden_logistic")]
        before = np.maximum.accumulate(np.maximum.reduce([methods[m] for m in previous]))
        after = np.maximum.accumulate(np.maximum.reduce(list(methods.values())))
        ax.step(100*x,100*before,where="post",color=GRAY,ls="--",lw=1.8,label="Before RCP runs",zorder=4)
        ax.step(100*x,100*after,where="post",color=COLORS["combined"],lw=2.2,label="Including RCP runs")
        ax.fill_between(100*x,100*before,100*after,step="post",color="#B5E5DD")
        ax.set(title=title, xlabel="Maximum search rate (%)", ylabel="Best observed accuracy (%)", xlim=(0,100))
        ax.legend(loc="lower right")
    save(fig, out/"frontier.png")

    fig, axes = layout("How much does accuracy change at the same cost?",
        "Difference in percentage points   /   95% paired bootstrap intervals   /   Positive values favor the named method",
        width=12.5,height=4.9)
    fig.subplots_adjust(left=.16,wspace=.72)
    for ax, setting, a, baselines, title in [
        (axes[0],"own","combined",("model","dataset","ablation"),"Combined ×10 vs. other adapters"),
        (axes[1],"shared","hidden_mlp",("model","feature_mlp","feature_logistic"),"Hidden MLP vs. other routers")]:
        ax.axvline(0, color=GRAY, lw=1)
        labels = []
        for i, b in enumerate(baselines):
            for j, q in enumerate((.25,.5)):
                d = next(r for r in tables["paired"] if r["setting"]==setting and r["a"]==a and r["b"]==b and r["quota"]==q)
                y = 5 - (2*i+j)
                color = "#007D72" if j else "#4763B9"
                ax.plot([100*d["lo"],100*d["hi"]],[y,y], color=color,lw=2)
                ax.scatter(100*d["accuracy_diff"],y,s=36,color=color,zorder=4)
                labels.append(f"{LABELS[b]}  ·  {int(q*100)}%")
        ax.set_yticks(range(5,-1,-1), labels, fontsize=9)
        ax.set(xlim=(-1.5,3.5), ylim=(-.6,5.6), xlabel="Accuracy difference (points)", title=title)
    save(fig, out/"paired.png")

    fig, axes = layout("Probability quality and retrieval gain",
        "Hidden MLP   /   Each dot on the left is a nonempty 10-point probability bin   /   Each group on the right contains 200 questions")
    ax, bx = axes
    ax.plot([0,1],[0,1], ls="--", color=GRAY, lw=1)
    for key, color in [("direct", COLORS["model"]), ("retrieved", COLORS["hidden_mlp"])]:
        bins = studies["hidden"]["models"]["mlp"]["test"][key]["bins"]
        ax.scatter([b["predicted"] for b in bins],[b["observed"] for b in bins],label=key.capitalize(),
                   s=[20 + 4*np.sqrt(b["n"]) for b in bins],color=color,alpha=.85)
    ax.set(title="Both heads overestimate correctness",xlabel="Mean predicted probability",ylabel="Observed accuracy")
    ax.legend()
    groups = [r for r in tables["gain_bins"] if r["model"] == "hidden_mlp"]
    x = np.arange(1,11)
    bx.axhline(0, color=GRAY, lw=1)
    bx.plot(x,[r["predicted"] for r in groups], color=COLORS["model"],marker="o",label="Predicted gain")
    bx.vlines(x,[r["low"] for r in groups],[r["high"] for r in groups],color=COLORS["hidden_mlp"])
    bx.scatter(x,[r["observed"] for r in groups],color=COLORS["hidden_mlp"],label="Observed gain (95% CI)")
    bx.set(title="The lowest predicted gains reverse sign", xticks=x,
           xlabel="Predicted gain decile, low to high",ylabel="Change in correctness")
    bx.legend()
    for a in axes:
        a.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig,out/"calibration.png")

    fig, (ax,bx) = layout("Conversational wrappers and selective answering",
        "Prompts paired by question   /   Selective risk uses fixed evidence and penalty 0.05   /   Dots mark validation cutoffs")
    fig.subplots_adjust(left=.14,wspace=.31)
    for i, r in enumerate(tables["robustness"]):
        y = 7-i
        ax.plot([r["original_search"],r["variant_search"]],[y,y],color="#B7C4CD",lw=2)
        ax.scatter(r["original_search"],y,marker="o",s=64,zorder=3,color=COLORS["model"],label="Original" if not i else None)
        ax.scatter(r["variant_search"],y,marker="D",s=23,zorder=4,color="#ED8B33",label="Edited" if not i else None)
    ax.set_yticks(range(7,-1,-1),["Factual chat","GSM8K chat","Math chat","Math rewrite"]*2,fontsize=9)
    ax.axhline(3.5,color=GRAY,ls=":")
    for y, label in ((6.6,"Combined ×10"),(2.6,"Text logistic")):
        ax.text(.47,y,label,color=GRAY,ha="center",fontsize=9)
    ax.set(xlabel="Search rate",title="Wrapping factual questions suppresses search",ylim=(-.5,8.9))
    ax.legend(loc="upper center",ncol=2,fontsize=9)
    for name, study in studies.items():
        ab = study["abstention"]
        active = [r for r in ab["curve"] if r["risk"] is not None]
        k = name+"_mlp"
        bx.plot([r["coverage"] for r in active],[r["risk"] for r in active],color=COLORS[k],lw=2,label=LABELS[k])
        bx.scatter(ab["tuned"]["coverage"],1-ab["tuned"]["selective_accuracy"],s=70,
                   color=COLORS[k],edgecolors="white",zorder=3)
    bx.set(title="Error among answered questions",xlabel="Coverage",ylabel="Selective error")
    bx.legend(loc="lower right")
    for a in (ax,bx):
        a.xaxis.set_major_formatter(PercentFormatter(1))
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, out/"robustness.png")

    fig, (ax,bx) = layout("Training and model selection",
        "LoRA loss weights differ across runs   /   Estimator dots mark minimum validation BCE before temperature scaling")
    for k in ("dataset","model","combined","ablation"):
        trace = [r for r in training[k]["trace"] if "lr" in r]
        ax.plot([r["step"] for r in trace], [r["loss"] for r in trace], label=LABELS[k], color=COLORS[k],lw=1.8)
    ax.set(title="LoRA training loss", xlabel="Optimizer step", ylabel="Weighted loss")
    for name, study in studies.items():
        for kind, data in study["models"].items():
            k = name+"_"+kind
            bx.plot(range(1,41),data["history"],color=COLORS[k],label=LABELS[k],lw=1.6)
            bx.scatter(data["epoch"],data["raw_val_bce"],color=COLORS[k],edgecolors="white",s=64,zorder=3)
    bx.set(title="Estimator validation loss",xlabel="Epoch",ylabel="Mean binary cross-entropy")
    for a in (ax,bx):
        a.legend(fontsize=9)
    save(fig, out/"training.png")
