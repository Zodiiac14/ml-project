"""Optional validation pilot. One trajectory yields both one- and two-lookup prefixes."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from label_with_model import (ANSWER_CUE, ANSWER_MAX_NEW, MODEL_NAME, Q_CLOSE, Q_OPEN,
                              QUERY_MAX_NEW, R_CLOSE, R_OPEN, QueryLM, WikipediaRetriever,
                              clean_text, decision_prompt, format_question, grade, grading_mode,
                              pick_device_dtype, select_passage, short_query)
from .data import REVISION, rows


def trajectory(q, generate, lookup, stop=-.5, decline=-1.5):
    """Reassess draft confidence after each new passage. Costs count attempted lookups."""
    if decline > stop:
        raise ValueError("decline threshold exceeds early-stop threshold")
    start = perf_counter()
    evidence, seen, snapshots = [], set(), {}
    attempts, reason = 0, "budget"
    best_answer, best_score = "", float("-inf")
    while True:
        answer, score, query = generate(q, evidence)
        if answer and score is not None and score > best_score:
            best_answer, best_score = answer, score
        if attempts:
            snapshots[attempts] = dict(answer=best_answer if best_score >= decline else "",
                                       operations=attempts, seconds=perf_counter()-start)
        if best_score >= stop:
            reason = "confident"
            break
        if attempts >= 2:
            break
        key = " ".join(clean_text(query).casefold().split()).strip(" ?.!")
        if not key or key in seen:
            reason = "empty_or_duplicate_query"
            break
        seen.add(key)
        attempts += 1
        try:
            passage = lookup(query, q)
        except (OSError, RuntimeError, TimeoutError):
            passage = ""
        if not passage:
            reason = "retrieval_failed"
            break
        evidence.append((query, passage))
    final = dict(answer=best_answer if best_score >= decline else "", operations=attempts,
                 seconds=perf_counter()-start, reason=reason)
    single = dict(snapshots[1], reason="budget") if attempts == 2 else final.copy()
    return {"single": single, "multi": final}


def prompt_ids(lm, q, evidence, limit=1024):
    """Preserve the question, tags and generation allowance. Share remaining tokens across passages."""
    ids = lm.encode(decision_prompt(q))
    blocks = [([lm.special[Q_OPEN]] + lm.encode(clean_text(query))[:QUERY_MAX_NEW] +
               [lm.special[Q_CLOSE], lm.special[R_OPEN]], lm.encode(clean_text(passage)))
              for query, passage in evidence]
    left = limit - len(ids) - ANSWER_MAX_NEW - len(lm.encode(ANSWER_CUE))
    left -= sum(len(prefix) + 1 + len(lm.encode("\n")) for prefix, _ in blocks)
    if left < 0:
        return None
    for prefix, text in blocks:
        ids += prefix + text[:left // len(blocks)] + [lm.special[R_CLOSE]] + lm.encode("\n")
    return ids + lm.encode(ANSWER_CUE)


def pilot(lm, retriever, samples):
    def generate(q, evidence):
        ids = prompt_ids(lm, q, evidence)
        if ids is None:
            return "", None, ""
        gen = lm.generate([ids], ANSWER_MAX_NEW, lm.eos_id, banned=[lm.special[Q_OPEN]])[0]
        ans = lm.answer_from(gen)
        # A short fallback question reformulated with the current candidate answer.
        query = short_query(q, 24)
        if evidence:
            query += " " + short_query(ans["answer"], 8)
        return ans["answer"], ans["mean_logprob"], query.strip()

    def lookup(query, q):
        # Bypass Retriever.retrieve's implicit second search on an empty response.
        docs = retriever.fetch_many([query])[0]
        return select_passage(docs, query, q, 100)[0] if docs else ""

    outcomes = []
    for d in samples:
        row = trajectory(format_question(d), generate, lookup)
        for item in row.values():
            item["correct"] = bool(item["answer"] and grade(d, item["answer"])[0])
        outcomes.append(dict(id=d["id"], **row))
    summary = {}
    for name in ("single", "multi"):
        records = [r[name] for r in outcomes]
        summary[name] = dict(n=len(records), accuracy=mean(float(r["correct"]) for r in records),
                             coverage=mean(float(bool(r["answer"])) for r in records),
                             operations=mean(r["operations"] for r in records),
                             seconds=mean(r["seconds"] for r in records))
    return dict(summary=summary, rows=outcomes, split="val", stop=-.5, decline=-1.5, revision=REVISION)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", required=True, help="Use GPU and send validation queries to Wikipedia")
    ap.add_argument("--user-agent", required=True, help="Wikipedia contact user agent")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    if not 1 <= args.limit <= 100 or "@" not in args.user_agent:
        ap.error("use 1 to 100 questions and include contact email")
    samples = [r for r in rows(Path("data/val.jsonl")) if grading_mode(r) == "short"][:args.limit]
    lm = QueryLM(MODEL_NAME, REVISION, *pick_device_dtype("cuda", "auto"))
    retriever = WikipediaRetriever(3, 100, args.output.parent, args.user_agent)
    result = pilot(lm, retriever, samples)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
