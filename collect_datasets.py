#!/usr/bin/env python3
"""Collect "needs search" vs "no search" examples for the when-to-search project.

needs_search=True  (knowledge-heavy factoid QA):
    akariasai/PopQA, google-research-datasets/nq_open, mandarjoshi/trivia_qa (rc.nocontext),
    optionally hotpotqa/hotpot_qa (fullwiki)
needs_search=False (self-contained tasks / post-training data):
    openai/gsm8k (main), databricks/databricks-dolly-15k (selected categories),
    HuggingFaceTB/smoltalk (everyday-conversations, smol-rewrite, smol-summarize)

Every row is normalised to
    {id, source, needs_search, prompt, answers, meta}
and written to <out_dir>/{train,val,test}.jsonl plus <out_dir>/stats.json.

Notes on the real datasets (things the mocked rows did not show):
  * PopQA only has a `test` split, and `possible_answers` is a JSON-encoded string.
    ~880 of its questions are ambiguous (same text, different entity and answer): skipped.
  * TriviaQA rc.nocontext/train repeats questions (138k rows, ~76k unique): deduplicated.
  * HotpotQA `test` has empty answers, so we sample from `train`. Only the light columns
    are read (the fullwiki parquet is ~330 MB because of the context paragraphs).
  * Dolly closed_qa / information_extraction / summarization rows only make sense with
    their `context` passage, so the context is appended to the prompt.
  * Every smoltalk everyday-conversation opens with a greeting ("Hi" -> "Hello! How can I
    help?"), so we skip the greeting exchange and use the first real user turn.
  * smol-rewrite / smol-summarize put the task instruction in the system message, so the
    prompt is "system + user text".

Usage:
    python collect_datasets.py                       # 5000 per source, no HotpotQA
    python collect_datasets.py --include-hotpot      # add HotpotQA as a 4th search source
    python collect_datasets.py --sources popqa gsm8k --per-source 200 --out-dir /tmp/small
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterator

from datasets import load_dataset

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

DOLLY_CATEGORIES = (
    "closed_qa",
    "information_extraction",
    "summarization",
    "classification",
    "creative_writing",
    "brainstorming",
)
SMOLTALK_SUBSETS = ("everyday-conversations", "smol-rewrite", "smol-summarize")

GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hiya|howdy|greetings|good\s+(morning|afternoon|evening))"
    r"(\s+there)?[\s!.,]*$",
    re.IGNORECASE,
)
GSM8K_CALC_RE = re.compile(r"<<[^>]*>>")


def clean(s) -> str:
    return s.strip() if isinstance(s, str) else ""


def uniq(xs) -> list[str]:
    """Strip, drop empties, de-duplicate while keeping order."""
    seen, out = set(), []
    for x in xs:
        x = clean(x)
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def norm_key(prompt: str) -> str:
    """Key used for cross-source de-duplication."""
    return re.sub(r"\s+", " ", prompt.lower()).strip(" ?.!\"'")


def make_row(source, idx, needs_search, prompt, answers, meta) -> dict | None:
    prompt, answers = clean(prompt), uniq(answers)
    if not prompt or not answers:
        return None
    return {
        "id": f"{source}-{idx}",
        "source": source,
        "needs_search": needs_search,
        "prompt": prompt,
        "answers": answers,
        "meta": meta,
    }


def shuffled(ds, seed):
    return ds.shuffle(seed=seed)


# --------------------------------------------------------------------------------------
# loaders: each yields normalised rows in a deterministic random order
# --------------------------------------------------------------------------------------


def load_popqa(seed: int) -> Iterator[dict]:
    ds = load_dataset("akariasai/PopQA", split="test")  # only split
    # ~880 question strings are shared by different entities with different answers
    # ("What is Will Smith's occupation?" -> actor vs comedian): ambiguous, so skip them.
    q_counts = Counter(ds["question"])
    for r in shuffled(ds, seed):
        if q_counts[r["question"]] > 1:
            continue
        try:
            answers = json.loads(r["possible_answers"])
        except (TypeError, json.JSONDecodeError):
            answers = [r.get("obj")]
        meta = {
            "popqa_id": r["id"],
            "subj": r["subj"],
            "prop": r["prop"],
            "obj": r["obj"],
            "s_pop": r["s_pop"],  # subject popularity (Wikipedia page views)
            "o_pop": r["o_pop"],
            "s_wiki_title": r["s_wiki_title"],
        }
        row = make_row("popqa", r["id"], True, r["question"], answers, meta)
        if row:
            yield row


def load_nq_open(seed: int) -> Iterator[dict]:
    ds = load_dataset("google-research-datasets/nq_open", split="train")
    ds = ds.add_column("_idx", list(range(len(ds))))
    for r in shuffled(ds, seed):
        row = make_row("nq_open", r["_idx"], True, r["question"], r["answer"], {})
        if row:
            yield row


def load_trivia_qa(seed: int) -> Iterator[dict]:
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    ds = ds.remove_columns(["entity_pages", "search_results"])
    for r in shuffled(ds, seed):
        a = r["answer"]
        meta = {
            "question_id": r["question_id"],
            "question_source": r["question_source"],
            "normalized_value": a["normalized_value"],
        }
        row = make_row(
            "trivia_qa", r["question_id"], True, r["question"], [a["value"], *a["aliases"]], meta
        )
        if row:
            yield row


def load_hotpot_qa(seed: int) -> Iterator[dict]:
    # Read only the light columns of the train shards (test has no answers).
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/hotpotqa/hotpot_qa/fullwiki/train-*.parquet"))
    if not files:
        raise RuntimeError("no HotpotQA fullwiki train shards found on the Hub")
    cols = ["id", "question", "answer", "type", "level"]
    tables = []
    for f in files:
        with fs.open(f) as fh:
            tables.append(pq.ParquetFile(fh).read(columns=cols))
    rows = pa.concat_tables(tables).to_pylist()
    random.Random(seed).shuffle(rows)
    for r in rows:
        meta = {"hotpot_id": r["id"], "type": r["type"], "level": r["level"]}
        row = make_row("hotpot_qa", r["id"], True, r["question"], [r["answer"]], meta)
        if row:
            yield row


def load_gsm8k(seed: int) -> Iterator[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.add_column("_idx", list(range(len(ds))))
    for r in shuffled(ds, seed):
        if "####" not in r["answer"]:
            continue
        solution, final = r["answer"].rsplit("####", 1)
        final = final.strip().replace(",", "")
        meta = {
            # worked solution without the <<48/2=24>> calculator annotations
            "solution": GSM8K_CALC_RE.sub("", solution).strip(),
        }
        row = make_row("gsm8k", r["_idx"], False, r["question"], [final], meta)
        if row:
            yield row


def load_dolly(seed: int) -> Iterator[dict]:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    ds = ds.add_column("_idx", list(range(len(ds))))
    ds = ds.filter(lambda r: r["category"] in DOLLY_CATEGORIES)
    for r in shuffled(ds, seed):
        instruction, context = clean(r["instruction"]), clean(r["context"])
        prompt = f"{instruction}\n\n{context}" if context else instruction
        meta = {"category": r["category"], "has_context": bool(context)}
        row = make_row("dolly", r["_idx"], False, prompt, [r["response"]], meta)
        if row:
            yield row


def _smoltalk_subset(subset: str, seed: int) -> Iterator[dict]:
    ds = load_dataset("HuggingFaceTB/smoltalk", subset, split="train")
    ds = ds.add_column("_idx", list(range(len(ds))))
    for r in shuffled(ds, seed):
        msgs = r["messages"]
        idx = f"{subset}-{r['_idx']}"
        if subset == "everyday-conversations":
            # skip the opening greeting exchange; take the first real user request
            for i in range(len(msgs) - 1):
                m, nxt = msgs[i], msgs[i + 1]
                if m["role"] == "user" and nxt["role"] == "assistant" and not GREETING_RE.match(m["content"]):
                    meta = {"subset": subset, "full_topic": r.get("full_topic"), "turn_index": i}
                    row = make_row("smoltalk", idx, False, m["content"], [nxt["content"]], meta)
                    if row:
                        yield row
                    break
        else:
            system = next((clean(m["content"]) for m in msgs if m["role"] == "system"), "")
            user = next((clean(m["content"]) for m in msgs if m["role"] == "user"), "")
            asst = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            prompt = f"{system}\n\n{user}" if system else user
            meta = {"subset": subset, "system": system}
            row = make_row("smoltalk", idx, False, prompt, [asst], meta)
            if row:
                yield row


def load_smoltalk(seed: int) -> Iterator[dict]:
    """Round-robin over the subsets so each gets ~1/3; a short subset is topped up by the rest."""
    its = [_smoltalk_subset(s, seed) for s in SMOLTALK_SUBSETS]
    while its:
        for it in list(its):
            try:
                yield next(it)
            except StopIteration:
                its.remove(it)


LOADERS: dict[str, tuple[bool, Callable[[int], Iterator[dict]]]] = {
    # name: (needs_search, loader)
    "popqa": (True, load_popqa),
    "nq_open": (True, load_nq_open),
    "trivia_qa": (True, load_trivia_qa),
    "hotpot_qa": (True, load_hotpot_qa),
    "gsm8k": (False, load_gsm8k),
    "dolly": (False, load_dolly),
    "smoltalk": (False, load_smoltalk),
}
DEFAULT_SOURCES = ["popqa", "nq_open", "trivia_qa", "gsm8k", "dolly", "smoltalk"]


# --------------------------------------------------------------------------------------
# length budget
# --------------------------------------------------------------------------------------


def get_length_fn(tokenizer_name: str | None):
    """Returns (fn(text)->length, unit). Uses the QueryLM tokenizer if available."""
    if tokenizer_name and tokenizer_name.lower() != "none":
        try:
            # Fast GPT-2 tokenizer straight from tokenizer.json: avoids the repo's
            # trust_remote_code prompt that AutoTokenizer triggers for this model.
            from transformers import PreTrainedTokenizerFast

            tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_name)
            return (lambda t: len(tok(t, add_special_tokens=False)["input_ids"])), "tokens"
        except Exception as e:  # offline, transformers missing, ...
            print(f"[warn] tokenizer {tokenizer_name!r} unavailable ({e}); using chars/4", file=sys.stderr)
    return (lambda t: (len(t) + 3) // 4), "approx_tokens(chars/4)"


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def summarize(xs):
    if not xs:
        return {}
    xs = sorted(xs)
    return {
        "mean": round(statistics.mean(xs), 1),
        "median": xs[len(xs) // 2],
        "p95": xs[min(len(xs) - 1, int(0.95 * len(xs)))],
        "max": xs[-1],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--per-source", type=int, default=5000)
    ap.add_argument("--sources", nargs="+", default=None, choices=list(LOADERS))
    ap.add_argument("--include-hotpot", action="store_true", help="add hotpot_qa to the default sources")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--tokenizer", default="Kausp11/querylm-dclm-1.4b", help="'none' to skip")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=1536,
        help="drop rows whose prompt + first answer exceed this (model context is 4095; "
        "leave room for few-shot examples and a retrieved passage)",
    )
    args = ap.parse_args()

    sources = args.sources or DEFAULT_SOURCES + (["hotpot_qa"] if args.include_hotpot else [])
    length, unit = get_length_fn(args.tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_keys: dict[str, str] = {}
    collected: dict[str, list[dict]] = {}
    drops: dict[str, Counter] = defaultdict(Counter)

    # search sources first so a (rare) cross-source duplicate keeps its search label
    for src in sorted(sources, key=lambda s: not LOADERS[s][0]):
        needs_search, loader = LOADERS[src]
        print(f"[{src}] loading (needs_search={needs_search}) ...", flush=True)
        rows = []
        for row in loader(args.seed):
            key = norm_key(row["prompt"])
            if key in seen_keys:
                drops[src]["duplicate" if seen_keys[key] == src else f"duplicate_of_{seen_keys[key]}"] += 1
                continue
            p_len, a_len = length(row["prompt"]), length(row["answers"][0])
            if p_len + a_len > args.max_tokens:
                drops[src]["too_long"] += 1
                continue
            seen_keys[key] = src
            row["meta"]["prompt_len"] = p_len
            row["meta"]["answer_len"] = a_len
            rows.append(row)
            if len(rows) >= args.per_source:
                break
        if len(rows) < args.per_source:
            print(f"[{src}] WARNING: only {len(rows)} rows available (< {args.per_source})", flush=True)
        collected[src] = rows
        print(f"[{src}] kept {len(rows)}  dropped {dict(drops[src])}", flush=True)

    # stratified split per source (rows are already in shuffled order)
    splits = {"train": [], "val": [], "test": []}
    for src, rows in collected.items():
        n = len(rows)
        n_test, n_val = round(n * args.test_frac), round(n * args.val_frac)
        splits["test"] += rows[:n_test]
        splits["val"] += rows[n_test : n_test + n_val]
        splits["train"] += rows[n_test + n_val :]
    rng = random.Random(args.seed)
    for name, rows in splits.items():
        rng.shuffle(rows)
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # stats
    stats = {"config": vars(args) | {"sources": sources, "length_unit": unit}, "drops": {}, "splits": {}, "sources": {}}
    stats["drops"] = {s: dict(c) for s, c in drops.items()}
    for name, rows in splits.items():
        c = Counter(r["source"] for r in rows)
        stats["splits"][name] = {
            "n": len(rows),
            "needs_search": sum(r["needs_search"] for r in rows),
            "by_source": dict(sorted(c.items())),
        }
    for src, rows in collected.items():
        stats["sources"][src] = {
            "needs_search": LOADERS[src][0],
            "n": len(rows),
            "prompt_len": summarize([r["meta"]["prompt_len"] for r in rows]),
            "answer_len": summarize([r["meta"]["answer_len"] for r in rows]),
            "answers_per_row": summarize([len(r["answers"]) for r in rows]),
        }
        sub = Counter(r["meta"].get("subset") or r["meta"].get("category") or r["meta"].get("type") for r in rows)
        if None not in sub:
            stats["sources"][src]["breakdown"] = dict(sub.most_common())
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # console table
    print(f"\nlengths in {unit}")
    hdr = f"{'source':<11}{'search':>7}{'train':>7}{'val':>6}{'test':>6}{'prompt med/p95':>17}{'answer med/p95':>17}"
    print(hdr + "\n" + "-" * len(hdr))
    for src, s in stats["sources"].items():
        per = {k: stats["splits"][k]["by_source"].get(src, 0) for k in splits}
        pl, al = s["prompt_len"], s["answer_len"]
        print(
            f"{src:<11}{str(s['needs_search']):>7}{per['train']:>7}{per['val']:>6}{per['test']:>6}"
            f"{pl.get('median', 0):>9}/{pl.get('p95', 0):<7}{al.get('median', 0):>9}/{al.get('p95', 0):<7}"
        )
    for name, s in stats["splits"].items():
        print(f"{name:<6} n={s['n']:<6} needs_search={s['needs_search']} ({s['needs_search'] / max(s['n'], 1):.1%})")
    print(f"\nwrote {', '.join(f'{k}.jsonl' for k in splits)} and stats.json to {out_dir}/")


if __name__ == "__main__":
    main()
