"""Local integrity checks for the downloaded RCP release and original experiments."""
import json
import math
import re
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from finetune_lora import auroc
from label_with_model import grade, grading_mode, SHOTS
from .data import REVISION, rows, unique
from .confidence import metrics
from .cost import decide, delta, top
from .abstention import select
from .value import diagnostics


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, context):
    if expected is None:
        check(actual is None, context)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5, err_msg=context)


def audit_inputs():
    # data.load separately checks global ID and normalized-question isolation.
    stats, train = {}, {}
    for split in ("train", "val", "test"):
        data = unique(rows(Path("data") / f"{split}.jsonl"))
        norm = lambda q: " ".join(re.findall(r"\w+", q.casefold()))
        prompts, subjects, passages, queries = set(), set(), set(), set()
        counts = dict(graded=0, shot_hits=0, train_prompt=0, train_subject=0,
                      train_passage=0, train_query=0, empty_passage=0)
        for row in rows(Path("labels") / f"{split}.jsonl"):
            d = data[row["id"]]
            if grading_mode(d) == "long":
                continue
            counts["graded"] += 1
            for action in ("no_search", "search"):
                saved = row[action]
                check(grade(d, saved["answer"])[0] == saved["correct"], f"{split}: base grade")
            prompt = norm(row["question"])
            counts["shot_hits"] += int(any(prompt == norm(s[10:]) for s in SHOTS.splitlines()
                                           if s.startswith("Question: ")))
            prop = d["meta"].get("subj")
            key = norm(prop) if prop else ""
            passage, query = row["search"]["passage"].strip(), norm(row["search"]["query"])
            counts["empty_passage"] += int(not passage)
            for name, item, group in [("prompt", prompt, prompts), ("subject", key, subjects),
                                      ("passage", passage, passages), ("query", query, queries)]:
                if item:
                    group.add(item)
                    counts["train_" + name] += int(item in train.get(name, ()))
        if split == "train":
            train = dict(prompt=prompts, subject=subjects, passage=passages, query=queries)
        stats[split] = counts
    return stats


def audit_jobs(root):
    jobs = {}
    for mode in ("smoke", "combined", "ablation", "hidden"):
        path = root / mode
        log = (path / "job.log").read_text()
        check((path / "DONE").is_file() and f"SUCCESS {mode}" in log and
              log.strip().endswith(f"{mode} exit=0") and "Traceback (" not in log, mode)
        check("GPU NVIDIA A100-SXM4-40GB" in log, mode)
        jobs[mode] = dict(done=True, success=True, exit=0, gpu="A100-SXM4-40GB")
        if mode == "hidden":
            for split, n in (("train", 16000), ("val", 2000), ("test", 2000)):
                check(f"{split} ({n}, 2048)" in log, split)
            check("Selected mlp" in log, mode)
            jobs[mode]["dimensions"] = 2048
        else:
            steps = 7 if mode == "smoke" else 579
            grad = float(re.search(r"First LoRA gradient norm (\S+)", log)[1])
            check(grad > 0 and math.isfinite(grad) and "LoRA OK: 144" in log and
                  f"Verified checkpoint at step {steps}" in log and REVISION in log, mode)
            if mode != "smoke":
                check("144 adapted layers, trained on combined labels" in log, mode)
            jobs[mode].update(verified_checkpoint_step=steps, first_gradient=grad)
    for path in list(root.glob("**/*.png")) + list(Path("results/offline").glob("*.png")) + list(Path(".").glob("lora_*/eval*.png")):
        check(mpimg.imread(path).size > 0, path)
    return jobs


def adapter(folder, name, split, training, evaluations):
    summary = read(folder / f"eval_{split}.json")
    config = summary["adapter_config"]
    check(summary["split"] == split and config["commit"] == REVISION and config["train_split"] == "train", name)
    check((folder / f"eval_{split}_curve.png").is_file(), name)
    if name not in training:
        log = list(rows(folder / "train_log.jsonl"))
        steps = [r["step"] for r in log if "lr" in r]
        expected = {"model": 492, "smoke": 7}.get(name, 579)
        val = [r for r in log if "val" in r]
        check(steps == list(range(1 if name == "smoke" else 20, expected, 1 if name == "smoke" else 20))
              + [expected] and val[-1]["step"] == expected and len(val) == config["epochs"]+1, name)
        json.dumps(log, allow_nan=False)
        training[name] = dict(config=config, trace=log)
    else:
        check(config == training[name]["config"], name + " inconsistent evaluation config")
    raw = unique(rows(folder / f"eval_{split}_rows.jsonl"))
    labels = unique(rows(Path("labels") / f"{split}.jsonl"))
    data = unique(rows(Path("data") / f"{split}.jsonl"))
    check(len(raw) == summary["n_questions"] and (set(raw) == set(data) or
          (name == "smoke" and len(raw) == 16)), name)
    graded = {}
    for key, r in raw.items():
        lab, d = labels[key], data[key]
        check(r["source"] == lab["source"] and lab["label"] == r["label_model"]
              and r["label_dataset"] == int(d["needs_search"]) and 0 <= r["p_search"] <= 1
              and r["decides_search"] == (r["p_search"] > .5), f"{name}/{key}")
        if grading_mode(d) != "long":
            for tag in ("no_search", "search"):
                check(grade(d, r["answer_"+tag])[0] == r["correct_"+tag], name + " grade")
            graded[key] = r
    check(len(graded) == summary["n_gradable"] == (13 if name == "smoke" else 2000), name)
    ps = np.array([r["p_search"] for r in graded.values()])
    own = np.array([[r["correct_no_search"], r["correct_search"]] for r in graded.values()], int)
    base = np.array([[labels[k][t]["correct"] for t in ("no_search", "search")] for k in graded], int)
    hit = lambda y, a: np.where(a, y[:, 1], y[:, 0]).mean()
    for k, y, act in [("never search", own, 0), ("always search", own, 1),
                      ("fine-tuned model decides", own, ps > .5),
                      ("oracle (best of both)", own, own[:, 1] > own[:, 0]),
                      ("base model, never (few-shot)", base, 0), ("base model, always (few-shot)", base, 1)]:
        m = summary["methods"][k]
        same([np.mean(act), hit(y, act)], [m["search_rate"], m["accuracy"]], name + k)
    for point in summary["curve"]:
        act = ps >= point["threshold"]
        same([act.mean(), hit(own, act)], [point["search_rate"], point["accuracy"]], name + " curve")
    for col in ("model", "dataset"):
        pairs = [(r["p_search"], r["label_"+col]) for r in raw.values() if r["label_"+col] is not None]
        same(auroc(*zip(*pairs)), summary[f"decision_auroc_vs_{col}_labels"], name + col)
    fact = [(r["p_search"], r["label_model"]) for r in raw.values() if r["label_dataset"] and r["label_model"] is not None]
    auc = auroc(*zip(*fact)) if fact else None
    if "decision_auroc_factual" in summary:
        same(auc, summary["decision_auroc_factual"], name)
        b = summary["base_outcomes_with_adapter_decisions"]
        same([hit(base, ps > .5), (ps > .5).mean()], [b["accuracy"], b["search_rate"]], name)
    evaluations.append(dict(model=name, split=split, rows=len(raw), graded=len(ps),
                            direct=own[:, 0].mean(), always=own[:, 1].mean(), oracle=own.max(1).mean(),
                            search=(ps > .5).mean(), accuracy=hit(own, ps > .5), shared=hit(base, ps > .5),
                            factual_n=len(fact), factual_auc=auc, ties=int((ps == .5).sum()),
                            inclusive_search=(ps >= .5).mean(), inclusive_accuracy=hit(own, ps >= .5)))
    return graded


def verify_study(study, folder, test, width):
    c = study["config"]
    check(study["counts"] == {"train": 16000, "val": 2000, "test": 2000}
          and (c["seed"], c["n_features"], c["penalty"], c["budget"], c["abstain"]) == (17, width, .05, .5, .15)
          and study["selected"] == min(study["models"], key=lambda k: study["models"][k]["val_bce"]) == "mlp", folder)
    for model in study["models"].values():
        check(len(model["history"]) == 40 and np.argmin(model["history"])+1 == model["epoch"], folder)
        same(min(model["history"]), model["raw_val_bce"], "best epoch")
    for f in ("budgets.png", "selective.png"):
        check((folder / f).is_file(), f)
    indexed = unique(rows(folder / "predictions.jsonl"))
    check(set(indexed) == set(test.ids), "prediction IDs")
    p = np.array([[indexed[k]["p0"], indexed[k]["p1"]] for k in test.ids])
    verify_predictions(study, "mlp", p, test.y)
    ab = study["abstention"]
    for row in ab["curve"] + [dict(ab[k], threshold=t) for k, t in (
            ("analytic", .15), ("tuned", ab["validation_cutoff"]), ("no_abstention", 0.))]:
        for key, v in metrics(test.y, select(p, .05, row["threshold"]), .05, .15).items():
            same(v, row[key], f"abstention {key}")
    return p


def verify_predictions(study, model, p, y):
    record = study["models"][model]
    for head, vals in diagnostics(p, y).items():
        for field in ("bce", "auroc", "brier", "ece"):
            same(vals[field], record["test"][head][field], head + field)
    for m in record["cost"]:
        for name, action in [("analytic", decide(p, m["penalty"])), ("capped", decide(p, m["penalty"], .5)),
                             ("tuned", delta(p) >= m["validation_threshold"])]:
            for k, v in metrics(y, action, m["penalty"]).items():
                same(v, m[name][k], name + k)
    for row in study["matched"][model]:
        same(metrics(y, top(delta(p), row["search"], 17))["accuracy"], row["accuracy"], model)
