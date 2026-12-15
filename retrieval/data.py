"""Strict, ID-aligned views of the existing fixed-evidence experiment."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from label_with_model import format_question, grading_mode

REVISION = "02b81e48f11cc84ab7f38829c700487aec621f79"
SPLITS = ("train", "val", "test")
FEATURES = ("entropy", "log_p_answer", "log_p_web", "top_margin", "log_words",
            "log_chars", "digits", "uppercase", "punctuation", "wh_start")


def features(question, router):
    """Only the question and the decision-position distribution are in scope."""
    top = router["top5"]
    return [
        router["entropy"], math.log(max(router["p_answer"], 1e-30)),
        math.log(max(router["p_web_query"], 1e-30)), top[0][1] - top[1][1],
    ] + text_features(question)


def text_features(question):
    words = question.split()
    return [
        math.log1p(len(words)), math.log1p(len(question)),
        sum(c.isdigit() for c in question), sum(c.isupper() for c in question),
        sum(c in ",;:()\"?!." for c in question),
        int(words[0].lower() in {"what", "where", "who", "when", "why", "how", "which"}),
    ]


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def unique(rows_iter):
    result = {}
    for row in rows_iter:
        key = row["id"]
        if key in result:
            raise ValueError(f"duplicate id {key}")
        result[key] = row
    return result


@dataclass
class Split:
    name: str
    ids: list
    questions: list
    source: np.ndarray
    x: np.ndarray
    y: np.ndarray
    direct: np.ndarray
    labels: list


def load_split(root, name, seen):
    data = unique(rows(root / "data" / f"{name}.jsonl"))
    ids, questions, sources, x, y, direct, labels = [], [], [], [], [], [], []
    for r in rows(root / "labels" / f"{name}.jsonl"):
        key = r["id"]
        d = data.pop(key, None)
        if d is None or r["source"] != d["source"] or r["grading"] != grading_mode(d):
            raise ValueError(f"{name}: missing, duplicate or mismatched id {key}")
        q = format_question(d)
        if q[:500] != r["question"]:
            raise ValueError(f"{name}: wrong question at {key}")
        normalized = " ".join(q.lower().split()).strip(" ?.!\"'")
        if ("id", key) in seen or ("question", normalized) in seen:
            raise ValueError(f"duplicate across samples at {key}")
        seen.update([("id", key), ("question", normalized)])
        if r["grading"] == "long":
            continue
        targets = [(r[k] or {}).get("correct") for k in ("no_search", "search")]
        if not all(type(t) is bool for t in targets):
            raise ValueError(f"incomplete outcomes at {key}")
        ids.append(key)
        questions.append(q)
        sources.append(r["source"])
        x.append(features(q, r["router_features"]))
        y.append(targets)
        ns = r["no_search"]
        direct.append([ns["first_token_entropy"], -ns["mean_logprob"]])
        labels.append(r["label"])
    if data or not ids or not np.isfinite(x).all() or not np.isfinite(direct).all():
        raise ValueError(f"{name}: incomplete labels or features")
    return Split(name, ids, questions, np.array(sources), np.array(x, float),
                 np.array(y, int), np.array(direct), labels)


def load(root=Path(".")):
    seen = set()
    return tuple(load_split(Path(root), name, seen) for name in SPLITS)
