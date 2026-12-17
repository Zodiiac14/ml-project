"""Fixed-outcome policies and verification of archived end-to-end results."""
import json
import numpy as np

from finetune_lora import auroc
from .data import rows, unique


def confidence(s):
    # Larger = more inclined to search. The last two require a direct-answer pass.
    return {"entropy": s.x[:, 0], "answer_surprisal": -s.x[:, 1],
            "web_logprob": s.x[:, 2], "negative_margin": -s.x[:, 3],
            "answer_first_entropy": s.direct[:, 0], "draft_surprisal": s.direct[:, 1]}


def threshold(scores, y, penalty):
    """Choose validation utility optimum over distinct decisions, breaking ties toward less search."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    k = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
    gain = np.r_[0, np.cumsum((y[:, 1] - y[:, 0])[order])]
    best = k[np.argmax(gain[k] - penalty * k)]
    return float(sorted_scores[best - 1] if best else np.nextafter(sorted_scores[0], np.inf))


def metrics(y, action, penalty=0., abstain=0.):
    """0 direct, 1 retrieve, 2 decline. All rates except selective accuracy use all rows."""
    if action.shape != (len(y),) or not np.isin(action, [0, 1, 2]).all():
        raise ValueError("invalid actions")
    answered = action != 2
    correct = np.where(action == 1, y[:, 1], y[:, 0]) * answered
    accuracy = float(correct.mean())
    rate = float((action == 1).mean())
    declined = float((~answered).mean())
    return dict(n=len(y), accuracy=accuracy, search=rate, coverage=float(answered.mean()),
                abstention=declined, utility=accuracy - penalty * rate + abstain * declined,
                selective_accuracy=float(correct.sum() / answered.sum()) if answered.any() else None)


def report(s, action, penalty=0., abstain=0.):
    summary = metrics(s.y, action, penalty, abstain)
    # Wilson interval for the probability of a correct response on a random question.
    p, n, z = summary["accuracy"], len(action), 1.96
    mid = p + z*z/(2*n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    summary["accuracy_ci95"] = [float((mid + k*half)/(1+z*z/n)) for k in (-1, 1)]
    summary["by_source"] = {str(src): metrics(s.y[ix], action[ix], penalty, abstain)
                            for src in np.unique(s.source) if (ix := s.source == src).any()}
    return summary


def historical(root, test):
    """Reproduce original metrics on each generator and return scores for controlled replay."""
    audit, scores = {}, {}
    for mode in ("dataset", "model"):
        folder = root / f"lora_{mode}"
        saved = unique(rows(folder / "eval_test_rows.jsonl"))
        graded = {k for k, r in saved.items() if "correct_no_search" in r}
        if graded != set(test.ids):
            raise ValueError("LoRA evaluation IDs do not match")
        aligned = [saved[k] for k in test.ids]
        if any(r["source"] != src or r["label_model"] != lab
               for r, src, lab in zip(aligned, test.source, test.labels, strict=True)):
            raise ValueError("misaligned LoRA rows")
        ps = np.array([r["p_search"] for r in aligned])
        y = np.array([[r["correct_no_search"], r["correct_search"]] for r in aligned], int)
        result = metrics(y, ps > .5)
        expected = json.loads((folder / "eval_test.json").read_text())["methods"]["fine-tuned model decides"]
        if (result["accuracy"], result["search"]) != (expected["accuracy"], expected["search_rate"]):
            raise ValueError(f"{mode} summary disagrees with raw rows")
        idx = [i for i, r in enumerate(aligned) if r["source"] != "gsm8k" and r["label_model"] is not None]
        result.update(factual_n=len(idx), factual_auroc=auroc(ps[idx], [test.labels[i] for i in idx]))
        audit[mode] = result
        scores["lora_" + mode] = ps
    return audit, scores


def evaluate(val, test, lora, penalty, seed):
    validation = confidence(val)
    scores = confidence(test)
    cutoffs = {k: threshold(v, val.y, penalty) for k, v in validation.items()}
    scores.update(lora)
    decisions = {k: v >= cutoffs[k] if k in cutoffs else v > .5 for k, v in scores.items()}
    scores["random"] = np.random.default_rng(seed).random(len(test.y))
    scores["oracle"] = test.y[:, 1] - test.y[:, 0]
    decisions.update(random=scores["random"] > .5, oracle=scores["oracle"] > penalty,
                     never=np.zeros(len(test.y), bool), always=np.ones(len(test.y), bool))
    results = {k: report(test, act, penalty) for k, act in decisions.items()}
    for k, v in scores.items():
        results[k]["auroc_search_fixes"] = auroc(v, scores["oracle"] > 0)
    return dict(validation_thresholds=cutoffs, test=results), scores
