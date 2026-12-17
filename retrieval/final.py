"""Reconcile one local RCP collection and compute paired scientific comparisons."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from finetune_lora import auroc
from . import final_audit as audit, value
from .confidence import confidence, metrics
from .cost import delta
from .data import load, rows, unique

LORAS = ("dataset", "model", "combined", "ablation")
MLPS = ("feature_mlp", "hidden_mlp")
SEED = 17
PENALTY = .05
BOOT = 10000


def save_table(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def exact(wins, losses):
    """Two-sided exact sign test on discordant pairs (McNemar for binary data)."""
    n = wins + losses
    return min(1., (2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1))) / (1 << n))


def interval(d):
    """Question-paired bootstrap of a mean, conditional on the observed assignments."""
    rng = np.random.default_rng(2026)
    vals, counts = np.unique(d, return_counts=True)
    if len(vals) <= 32:
        means = (rng.multinomial(len(d), counts/len(d), BOOT) * vals).sum(1) / len(d)
    else:
        means = np.concatenate([rng.choice(d, (200, len(d))).mean(1) for _ in range(BOOT//200)])
    return np.quantile(means, [.025, .975])


def wilson(rate, n):
    z = 1.96
    radius = z * np.sqrt((rate*(1-rate) + z*z/(4*n))/n)
    return (rate + z*z/(2*n) + np.array([-radius, radius])) / (1+z*z/n)


def rank(scores):
    tie = np.random.default_rng(SEED).random(len(scores))
    return np.lexsort((tie, -scores)).argsort()


def curve(y, ranks):
    """Correct answers at every exact integer search quota including 0."""
    gain = y[:, 1] - y[:, 0]
    return (y[:, 0].sum() + np.r_[0, gain[ranks.argsort()].cumsum()]) / len(y)


def compare(setting, quota, a, b, hit, actions):
    diff = hit[a].astype(int) - hit[b].astype(int)
    cost = actions[a].astype(int) - actions[b].astype(int)
    utility = diff - PENALTY * cost
    win, loss = int((diff > 0).sum()), int((diff < 0).sum())
    lo, hi = interval(diff)
    sl, sh = interval(cost) if quota == "default" else (0., 0.)
    ul, uh = interval(utility) if quota == "default" else (lo, hi)
    # When quotas match, utility differences for the batch equal accuracy differences.
    return dict(setting=setting, quota=quota, a=a, b=b, n=len(diff), wins=win, losses=loss,
                accuracy_diff=diff.mean(), lo=lo, hi=hi, p_exact=exact(win, loss),
                search_diff=cost.mean(), search_lo=sl, search_hi=sh,
                utility_diff=utility.mean(), utility_lo=ul, utility_hi=uh)


def source_rows(name, setting, source, y, act):
    for src in ["all", *np.unique(source)]:
        i = source == src if src != "all" else np.ones(len(y), bool)
        m = metrics(y[i], act[i], PENALTY)
        lo, hi = wilson(m["accuracy"], m["n"])
        gain = y[i, 1] - y[i, 0]
        yield dict(method=name, setting=setting, source=src, n=m["n"], search=m["search"],
                   accuracy=m["accuracy"], low=lo, high=hi, utility=m["utility"],
                   fixes=int((act[i] & (gain == 1)).sum()), harms=int((act[i] & (gain == -1)).sum()))


def frontier(curves, old, new):
    # A Pareto point must set a new record, including against every cheaper quota.
    best_old = np.maximum.reduce([curves[k] for k in old])
    best_new = np.maximum.reduce([curves[k] for k in new])
    old_envelope = np.maximum.accumulate(best_old)
    best = np.maximum(best_old, best_new)
    all_envelope = np.maximum.accumulate(best)
    out = []
    for i in range(len(best)):
        if not i or best[i] > all_envelope[i-1]:
            out.append(dict(k=i, search=i/(len(best)-1), accuracy=best[i],
                            methods="|".join(m for m in old+new if curves[m][i] == best[i]),
                            previous_best_at_most=old_envelope[i], improvement=best[i]-old_envelope[i]))
    return out


def robustness(root, config):
    table = []
    for name, path in [("combined", root/"combined/paired.json"), ("text_logistic", Path("results/paired.json"))]:
        record = audit.read(path)
        if name == "combined":
            audit.check(record["config"] == config and record["cutoff"] == .5, name)
        for variant, d in record["pairs"].items():
            n, pos, neg = d["n"], d["to_search"], d["to_direct"]
            audit.check(n == (1500 if variant == "factual_chat" else 500) and pos+neg == d["flips"], variant)
            audit.same((pos-neg)/n, d["variant_search"] - d["original_search"], variant)
            audit.same((pos+neg)/n, d["flip_rate"], variant)
            lo, hi = wilson(d["flip_rate"], n)
            table.append(dict(model=name, variant=variant, **d, flip_lo=lo, flip_hi=hi, p_exact=exact(pos, neg)))
    return table


def value_tables(studies, predictions, y, tables):
    for group, study in studies.items():
        for kind, model in study["models"].items():
            for j, head in enumerate(("direct", "retrieved")):
                before, after = model["uncalibrated"][head], model["test"][head]
                tables["calibration"].append(dict(model=group+"_"+kind, head=head, epoch=model["epoch"],
                    val_joint_bce=model["val_bce"], temperature=model["temperature"][j],
                    raw_bce=before["bce"], raw_brier=before["brier"], raw_ece=before["ece"],
                    bce=after["bce"], brier=after["brier"], ece=after["ece"], auroc=after["auroc"],
                    mean_predicted=sum(b["predicted"]*b["n"] for b in after["bins"])/len(y),
                    observed=y[:, j].mean()))
            for m in model["cost"]:
                for rule in ("analytic", "capped", "tuned"):
                    v = m[rule]
                    tables["cost"].append(dict(model=group+"_"+kind, penalty=m["penalty"], rule=rule,
                        cutoff=m["validation_threshold"] if rule == "tuned" else m["penalty"],
                        search=v["search"], accuracy=v["accuracy"], utility=v["utility"]))
        ab = study["abstention"]
        for k, t in [("no_abstention", 0.), ("analytic", .15), ("tuned", ab["validation_cutoff"])]:
            d = ab[k]
            tables["abstention"].append(dict(model=group+"_mlp", rule=k, cutoff=t,
                **{field: d[field] for field in ("accuracy","selective_accuracy","search","coverage","abstention","utility")}))
    for key, p in predictions.items():
        for i, group in enumerate(np.array_split(delta(p).argsort(), 10)):
            gain = y[group, 1]-y[group, 0]
            lo, hi = interval(gain)
            tables["gain_bins"].append(dict(model=key, decile=i+1, n=len(group),
                predicted=delta(p)[group].mean(), observed=gain.mean(), low=lo, high=hi))
    fp, hp = [predictions[k] for k in MLPS]
    def loss(p):
        return -np.log(np.clip(np.where(y, p, 1-p), 1e-12, 1))
    for measure, diff in [("bce", loss(hp)-loss(fp)), ("brier", (hp-y)**2 - (fp-y)**2)]:
        for j, head in enumerate(("direct", "retrieved", "joint")):
            d = diff[:, j] if j < 2 else diff.mean(1)
            lo, hi = interval(d)
            tables["probability_diffs"].append(dict(hidden_minus_feature=measure, head=head, diff=d.mean(), low=lo, high=hi))


def auc_contrast(a, b, labels):
    """Correlated AUC difference using the paired positive and negative placements."""
    def pairwise(s):
        d = s[labels, None] - s[~labels]
        return (d > 0).astype(float) + .5*(d == 0)
    gap = pairwise(a) - pairwise(b)
    se = np.sqrt(sum(gap.mean(1-j).var(ddof=1)/gap.shape[j] for j in (0, 1)))
    return dict(diff=gap.mean(), lo=gap.mean()-1.96*se, hi=gap.mean()+1.96*se)


def stratified(test, ranks):
    """Keep source counts fixed to each router's allocation. Diagnostic only."""
    records = []
    for quota in (.25, .5):
        for anchor in ("model", "hidden_mlp"):
            mask = ranks[anchor] < round(quota*len(test.y))
            acts, hit = {}, {}
            for router in ("model", "hidden_mlp"):
                act = np.zeros(len(mask), bool)
                for source in np.unique(test.source):
                    i = test.source == source
                    act[i] = ranks[router][i].argsort().argsort() < mask[i].sum()
                acts[router] = act
                hit[router] = np.where(act, test.y[:, 1], test.y[:, 0])
            audit.check(np.array_equal(acts[anchor], mask), "allocation mismatch")
            c = compare("fixed_source_"+anchor, quota, "hidden_mlp", "model", hit, acts)
            records.append(dict(**c, model_accuracy=hit["model"].mean(), hidden_accuracy=hit["hidden_mlp"].mean()))
    return records


def holm(records):
    previous = 0.
    for i, item in enumerate(sorted(records, key=lambda x:x["p_exact"])):
        previous = min(1., max(previous, (len(records)-i)*item["p_exact"]))
        item["p_holm"] = previous


def analyze(root, out):
    torch.set_num_threads(1)
    train, val, test = load()
    jobs, overlap = audit.audit_jobs(root), audit.audit_inputs()
    training, evaluations, scores, answers = {}, [], {}, {}
    for name in (*LORAS, "smoke"):
        path = Path("lora_"+name) if name in LORAS[:2] else root/name
        if name not in LORAS[:2]:
            audit.adapter(path, name, "val", training, evaluations)
        if name != "smoke":
            data = audit.adapter(path, name, "test", training, evaluations)
            scores[name] = np.array([data[k]["p_search"] for k in test.ids])
            answers[name] = np.array([[data[k]["correct_no_search"], data[k]["correct_search"]] for k in test.ids], int)
    c10, c1 = (training[k]["config"] for k in LORAS[2:])
    audit.check({k for k in set(c10)|set(c1) if c10.get(k) != c1.get(k)} == {"decision_weight"}
                and (c10["decision_weight"], c1["decision_weight"]) == (10, 1), "ablation config")
    folders = {"feature": Path("results/offline"), "hidden": root/"hidden/results"}
    studies = {k:audit.read(d/"results.json") for k,d in folders.items()}
    predictions = {k+"_mlp":audit.verify_study(studies[k], d, test, 10 if k == "feature" else 2058)
                   for k,d in folders.items()}
    # Recreate the missing feature-logistic row scores on CPU. Require agreement with archived results.
    logistic = value.fit(train, val, "logistic", SEED)
    predictions["feature_logistic"] = value.predict(logistic, test.x)
    audit.verify_predictions(studies["feature"], "logistic", predictions["feature_logistic"], test.y)
    scores.update({k:delta(p) for k,p in predictions.items()})
    scores.update(confidence(test))
    n, y = len(test.ids), test.y
    scores["random"] = np.random.default_rng(SEED).random(n)
    scores["oracle"] = y[:,1]-y[:,0]
    ranks = {k:rank(v) for k,v in scores.items()}
    shared = {k:curve(y, r) for k,r in ranks.items()}
    own = {k:curve(answers[k], ranks[k]) for k in LORAS}
    grid = [int(round(m["search"]*n)) for m in studies["hidden"]["matched"]["mlp"]]
    for group, study in studies.items():
        for key, record in study["matched"].items():
            label = group+"_"+key if key in ("logistic","mlp") else key.removeprefix("lora_")
            audit.same([v["search"] for v in record], np.array(grid)/n, "grid")
            if label in shared:
                audit.same([v["accuracy"] for v in record], shared[label][grid], label)
    # Only aggregate results were collected for hidden logistic. Never interpolate its predictions.
    grid_shared = {k:v[grid] for k,v in shared.items()}
    grid_shared["hidden_logistic"] = np.array([v["accuracy"] for v in studies["hidden"]["matched"]["logistic"]])
    settings = {"shared": shared, "own": own}
    tables = {key:[] for key in ("calibration","cost","abstention","gain_bins","probability_diffs","paired",
                                 "by_source","crossed","sensitivity","ranking","training")}
    tables["adapters"] = evaluations
    tables["robustness"] = robustness(root, c10)
    tables["matched_shared"] = [dict(k=k, search=k/n, **{m:v[i] for m,v in grid_shared.items()}) for i,k in enumerate(grid)]
    tables["matched_own"] = [dict(k=k, search=k/n, **{m:v[k] for m,v in own.items()}) for k in grid]
    value_tables(studies, predictions, y, tables)
    for model, log in training.items():
        for e in log["trace"]:
            if "val" in e:
                d = e["val"]
                tables["training"].append(dict(model=model, step=e["step"], epoch=e.get("epoch",0),
                     loss=d["loss"], decision_auc=d["decision_auroc"], decision_accuracy=d["decision_acc"],
                     **{k+"_ce":d.get("token_ce",{}).get(k) for k in ("decision","query","answer")}))
    actions = {k:scores[k] > .5 for k in LORAS}
    actions.update({k:delta(p) > PENALTY for k,p in predictions.items()})
    for key, act in actions.items():
        for generator, outcomes in {"base": y, **answers}.items():
            m = metrics(outcomes, act, PENALTY)
            tables["crossed"].append(dict(router=key, generator=generator, search=m["search"], accuracy=m["accuracy"]))
    factual = np.array([v is not None for v in test.labels]) & (test.source != "gsm8k")
    tables["within_source"] = stratified(test, ranks)
    labels = np.array(test.labels)[factual].astype(bool)
    tables["auc_diffs"] = [dict(a=a, b=b, **auc_contrast(scores[a][factual],scores[b][factual],labels))
                           for a,b in (("combined", "model"), ("combined", "ablation"),
                                       ("combined", "dataset"), ("hidden_mlp", "model"))]
    for key in actions:
        tables["ranking"].append(dict(method=key, fixes_auc=auroc(scores[key], y[:,1] > y[:,0]),
              factual_labeled_auc=auroc(scores[key][factual], np.array(test.labels)[factual]),
              shared_mean_accuracy=np.trapz(shared[key], dx=1/n),
              own_mean_accuracy=np.trapz(own[key], dx=1/n) if key in own else None))
    tr_passages = {r["search"]["passage"].strip() for r in rows(Path("labels/train.jsonl")) if r["grading"] != "long"}
    passages = {r["id"]:r["search"]["passage"].strip() for r in rows(Path("labels/test.jsonl"))}
    clean = np.array([bool(passages[k]) and passages[k] not in tr_passages for k in test.ids])
    tables["caps"] = []
    for setting, curves in settings.items():
        old = list(LORAS[:2])
        new = list(LORAS[2:])
        if setting == "shared":
            new += ["hidden_mlp"]
            old += [k for k in curves if k not in old+new and k != "oracle"]
        tables["frontier_"+setting] = frontier(curves, old, new)
        for cap in (.1, .25, .5, .604, .749, .75, 1.):
            k = round(n*cap)
            former = max(curves[m][:k+1].max() for m in old)
            best = max(curves[m][:k+1].max() for m in old+new)
            first, method = min((int(np.argmax(curves[m][:k+1])), m)
                                for m in old+new if curves[m][:k+1].max() == best)
            tables["caps"].append(dict(setting=setting, cap=cap, previous_best=former,
                    best=best, first_at=first/n, method=method, improvement=best-former))
        for quota in ("default", .1, .25, .5, .604, .749, .75):
            act = {k:actions[k] if quota == "default" else ranks[k] < round(n*quota) for k in actions if k in curves}
            hits = {}
            for k, a in act.items():
                yy = answers[k] if setting == "own" else y
                hits[k] = np.where(a, yy[:,1], yy[:,0])
                tables["by_source"].extend(source_rows(k, f"{setting}_{quota}", test.source, yy, a))
                if quota in ("default", .25, .5):
                    sub = a[clean] if quota == "default" else rank(scores[k][clean]) < int(clean.sum()*quota)
                    tables["sensitivity"].append(dict(setting=setting, quota=quota, method=k,
                        **metrics(yy[clean], sub, PENALTY)))
            pairs = [("combined","model"), ("combined","dataset"), ("combined","ablation"),
                     ("ablation","model"), ("ablation","dataset")]
            if setting == "shared":
                pairs += [("hidden_mlp",k) for k in act if k != "hidden_mlp"]
            for a,b in pairs:
                tables["paired"].append(compare(setting, quota, a, b, hits, act))
    holm(tables["paired"])
    # Compute a common at-most envelope on the saved grid, including both hidden estimators.
    prior = [k for k in grid_shared if k not in ("combined", "ablation", "hidden_mlp", "hidden_logistic", "oracle")]
    new = ["combined", "ablation", "hidden_mlp", "hidden_logistic"]
    tables["frontier_grid"] = frontier(grid_shared, prior, new)
    for row in tables["frontier_grid"]:
        row["k"] = grid[row["k"]]
        row["search"] = row["k"]/n
    out.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        save_table(out/(key+".csv"), table)
    summary = dict(collection=root.name, jobs=jobs, overlap=overlap, training=training,
                   n=n, verification="passed", bootstrap_replicates=BOOT, bootstrap_seed=2026,
                   paired_at_half_hidden_logistic=studies["hidden"]["paired_at_budget"]["logistic"])
    (out/"audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print("Verified", root.name, len(evaluations), "adapter evaluations,",len(tables["paired"]), "paired contrasts")
    return tables, studies, training, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, default=Path(".rcp/results/20261215-175457-24406-W5VlOB3E"))
    parser.add_argument("--output", type=Path, default=Path("results/final"))
    args = parser.parse_args()
    from .final_plots import render
    render(args.output, *analyze(args.collection, args.output))


if __name__ == "__main__":
    main()
