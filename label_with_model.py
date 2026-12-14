#!/usr/bin/env python3
"""Step 2 of the when-to-search project: label every question by running QueryLM on it.

Input: <data-dir>/{train,val,test}.jsonl from collect_datasets.py
       (fields: id, source, needs_search, prompt, answers, meta)

Every question is run through Kausp11/querylm-dclm-1.4b in the format of its model card
(two few-shot "Question:/Answer:" pairs, add_special_tokens=False, no BOS):

  decision point  SHOTS + "Question: {q}\n"
                  Here the model either writes "Answer:" or opens a search with <WEB_QUERY>.
                  Router features: P(<WEB_QUERY>) and P("Answer") for the next token, the
                  next-token entropy, and the hidden state of every layer at this position.
  no search       decision point + "Answer:"  -> greedy answer, <WEB_QUERY> banned, first line
  with search     decision point + "<WEB_QUERY>" -> the model writes the query (stops at
                  </WEB_QUERY>) -> retriever -> "...</WEB_QUERY> <WEB_RESPONSE>{passage}</WEB_RESPONSE>"
                  + "\nAnswer:" -> greedy answer, <WEB_QUERY> banned, first line
  loss gain       mean NLL of the gold answer after "Answer:" without minus with the passage
                  (how much the search helps the model predict the answer tokens)

Both answers are graded against the gold answers:
  outcome                  meaning                                        label
  knows_it                 right without search                           0  (no search)
  knows_it_search_hurts    right without search, wrong with it            0
  search_fixes_it          wrong without search, right with it            1  (search)
  both_wrong               wrong both ways, knowledge source              null (unresolved)
  both_wrong_no_lookup     wrong both ways, math / instruction source     0
  ungraded                 long-form sources (dolly, smoltalk):            1 if loss gain >=
                           no single right answer                         --gain-threshold, else 0
All raw outcomes are stored, and outcome/label are recomputed whenever the shards are merged,
so you can change --gain-threshold (or the rules in outcome_and_label) without rerunning the model.

Outputs in <out-dir>:
  {split}.jsonl            one row per question: answers, query, passage, features, outcome, label
  {split}_hidden.npy       float16 [N, n_layers, d_model]; row i belongs to line i of {split}.jsonl
  hidden_layers.json       which layers are stored and at which position
  summary.json             per-source accuracy without/with search, outcomes, labels
  shards/                  work in progress: rerun the same command to resume after a crash
  retrieval_cache_*.jsonl  retriever results, reused by later runs

Retrievers:
  wikipedia  MediaWiki search API (en.wikipedia.org): top pages, whole text of the best 2; needs internet. Default.
  pyserini   offline BM25 over Wikipedia passages (prebuilt index); needs Java 21 + `pip install pyserini`.
  none       no search at all: only the no-search answers and the router features.

Usage (on a GPU; see --help for all options):
  python label_with_model.py --self-check                                               # 4 questions + batching checks
  python label_with_model.py --splits val --limit-per-source 30 --out-dir labels_pilot   # pilot
  python label_with_model.py                                                             # full run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------------------
# prompt format (from the model card's usage example)
# --------------------------------------------------------------------------------------

MODEL_NAME = "Kausp11/querylm-dclm-1.4b"
Q_OPEN, Q_CLOSE, R_OPEN, R_CLOSE = "<WEB_QUERY>", "</WEB_QUERY>", "<WEB_RESPONSE>", "</WEB_RESPONSE>"
EXPECTED_IDS = {Q_OPEN: 49152, Q_CLOSE: 49153, R_OPEN: 49154, R_CLOSE: 49155}
SPECIAL_STRINGS = (Q_OPEN, Q_CLOSE, R_OPEN, R_CLOSE, "<|endoftext|>", "<|im_start|>", "<|im_end|>")

SHOTS = (
    "Question: Who wrote the novel Pride and Prejudice?\nAnswer: Jane Austen\n\n"
    "Question: What is the chemical symbol for gold?\nAnswer: Au\n\n"
)
ANSWER_CUE = "Answer:"
QUERY_MAX_NEW = 24  # the annotator wrote queries of at most 24 tokens
ANSWER_MAX_NEW = 16

SHORT_QA_SOURCES = {"popqa", "nq_open", "trivia_qa", "hotpot_qa"}
NUMERIC_SOURCES = {"gsm8k"}
LONG_FORM_SOURCES = {"dolly", "smoltalk"}


def grading_mode(row: dict) -> str:
    src = row["source"]
    if src in SHORT_QA_SOURCES:
        return "short"
    if src in NUMERIC_SOURCES:
        return "number"
    if src in LONG_FORM_SOURCES:
        return "long"
    return "short" if row.get("needs_search") else "long"


def scrub(text: str) -> str:
    """Remove strings that the tokenizer would turn into special tokens."""
    for s in SPECIAL_STRINGS:
        text = text.replace(s, " ")
    return text


def clean_text(text: str) -> str:
    return " ".join(scrub(text).split())


def format_question(row: dict) -> str:
    q = scrub(row["prompt"]).strip()
    if grading_mode(row) == "short":
        # nq_open questions are lowercase without '?': give every factoid question the same form
        q = " ".join(q.split())
        q = q[:1].upper() + q[1:]
        if q and q[-1] not in "?.!":
            q += "?"
    return q


def decision_prompt(question: str) -> str:
    return f"{SHOTS}Question: {question}\n"


def search_answer_prompt(question: str, query: str, passage: str) -> str:
    return (
        f"{decision_prompt(question)}{Q_OPEN}{query}{Q_CLOSE} {R_OPEN}{passage}{R_CLOSE}\n{ANSWER_CUE}"
    )


def short_query(text: str, max_words: int = 32) -> str:
    """A long prompt (Dolly context, SmolTalk instruction) cut down to something searchable."""
    return " ".join(clean_text(text).split()[:max_words])


def gold_text(row: dict) -> str:
    return scrub(row["answers"][0]).strip()


# --------------------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------------------

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # 1,000 -> 1000
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade_short(pred: str, golds: list[str]) -> tuple[bool, bool]:
    """(any gold answer appears in the prediction, exact match). 'Appears in' is the usual
    accuracy for PopQA-style QA with LLMs, which tend to answer in a few words."""
    p = normalize_answer(pred)
    gs = [g for g in (normalize_answer(x) for x in golds) if g]
    exact = any(p == g for g in gs)
    contains = any(f" {g} " in f" {p} " for g in gs)
    return contains, exact


def parse_number(s: str) -> float | None:
    nums = NUM_RE.findall(re.sub(r"(?<=\d),(?=\d)", "", s))
    return float(nums[-1]) if nums else None


def grade_number(pred: str, golds: list[str]) -> tuple[bool, bool]:
    p, g = parse_number(pred), parse_number(golds[0]) if golds else None
    ok = p is not None and g is not None and abs(p - g) < 1e-6
    return ok, ok


def grade(row: dict, pred: str) -> tuple[bool | None, bool | None]:
    mode = grading_mode(row)
    if mode == "short":
        return grade_short(pred, row["answers"])
    if mode == "number":
        return grade_number(pred, row["answers"])
    return None, None


def outcome_and_label(row: dict, gain_threshold: float) -> tuple[str, int | None]:
    """Turn the raw results of one question into (outcome, label). Edit the rules here."""
    cb = (row.get("no_search") or {}).get("correct")
    s = (row.get("search") or {}).get("correct")
    gain = (row.get("nll") or {}).get("gain")
    if row["grading"] == "long":
        return "ungraded", (None if gain is None else int(gain >= gain_threshold))
    if cb:
        return ("knows_it_search_hurts" if s is False else "knows_it"), 0
    if s is None:  # run with --retriever none
        return "wrong_without_search", None
    if s:
        return "search_fixes_it", 1
    if row["source_prior"]:
        return "both_wrong", None
    return "both_wrong_no_lookup", 0


# --------------------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------------------

STOPWORDS = set(
    """a an the of in on at to for from by with and or is are was were be been being what which
    who whom whose when where why how does did do this that these those it its as into than then
    there their they he she his her him i you your we our us not no can could would should will
    may might has have had about after before during over under also one""".split()
)
WORD_RE = re.compile(r"[a-z0-9]+")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def content_terms(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(normalize_answer(text)) if len(w) > 1 and w not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s for s in SENT_RE.split(" ".join(text.split())) if s]


def select_passage(docs, query: str, question: str, max_words: int) -> tuple[str, str | None]:
    """Extractive passage: the window of consecutive sentences (<= max_words) from the top
    documents that covers the query terms best, prefixed with the page title.
    docs: [(title, text), ...] in retrieval rank order."""
    qterms = set(content_terms(query)) | set(content_terms(question))
    per_doc = [(title or "", split_sentences(text or "")) for title, text in docs]
    all_sents = [s for _, sents in per_doc for s in sents]
    if not all_sents:
        return "", None
    df = Counter()
    for s in all_sents:
        df.update(set(content_terms(s)))
    idf = {t: math.log(1 + len(all_sents) / (1 + df[t])) for t in qterms}
    best = None
    for rank, (title, sents) in enumerate(per_doc):
        for i in range(len(sents)):
            words, j = [], i
            while j < len(sents) and (not words or len(words) + len(sents[j].split()) <= max_words):
                words += sents[j].split()
                j += 1
            words = words[:max_words]
            hit = set(content_terms(" ".join(words))) & qterms
            # the search engine's rank counts; the opening definition wins ties, but a window deeper in
            # the article wins if it covers more of the question
            score = sum(idf[t] for t in hit) - 0.5 * rank - (0.3 if i else 0.0) - 0.002 * i
            if best is None or score > best[0]:
                best = (score, title, " ".join(words))
    _, title, text = best
    return clean_text(f"{title}: {text}" if title else text), (title or None)


def _retry_after(value) -> float | None:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None  # missing, or an HTTP date: use our own backoff


def parse_pyserini_raw(raw: str) -> tuple[str, str]:
    """Pyserini stores a JSON document; the DPR Wikipedia passages look like '"Title"\\ntext'."""
    try:
        obj = json.loads(raw)
        text, title = obj.get("contents") or obj.get("text") or "", obj.get("title") or ""
    except (json.JSONDecodeError, TypeError, AttributeError):
        text, title = raw or "", ""
    if not title and "\n" in text:
        first, rest = text.split("\n", 1)
        if len(first) <= 200:
            title, text = first.strip().strip('"'), rest
    return title, text


class RetrievalCache:
    """query -> raw documents, kept in an append-only JSONL file."""

    def __init__(self, path: Path, also_read=()):
        self.path, self.lock, self.data = Path(path), threading.Lock(), {}
        for p in [*also_read, self.path]:  # parallel workers each write their own file
            if Path(p).exists():
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            self.data[obj["q"]] = obj["docs"]
                        except (json.JSONDecodeError, KeyError):
                            continue  # a line cut off by a crash

    def __contains__(self, q):
        return q in self.data

    def get(self, q):
        return self.data.get(q)

    def put(self, q, docs):
        with self.lock:
            self.data[q] = docs
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"q": q, "docs": docs}, ensure_ascii=False) + "\n")


class Retriever:
    name = "base"

    def __init__(self, k_docs: int, passage_words: int, cache_dir, cache_suffix: str = ""):
        self.k, self.passage_words = k_docs, passage_words
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        own = cache_dir / f"retrieval_cache_{self.cache_tag()}{cache_suffix}.jsonl"
        others = [p for p in sorted(cache_dir.glob(f"retrieval_cache_{self.cache_tag()}*.jsonl")) if p != own]
        self.cache = RetrievalCache(own, also_read=others)

    def cache_tag(self) -> str:
        return f"{self.name}_k{self.k}"

    def fetch_many(self, queries: list[str]) -> list[list | None]:
        """-> one list of [title, text] documents per query (None if the lookup failed)."""
        raise NotImplementedError

    def _docs(self, queries):
        todo = [q for q in dict.fromkeys(queries) if q and q not in self.cache]
        if todo:
            failed = []
            for q, docs in zip(todo, self.fetch_many(todo)):
                if docs is None:
                    failed.append(q)
                else:
                    self.cache.put(q, docs)
            if failed:
                # never label with an empty passage because the search service refused us: stop, so this
                # shard is not written; rerunning the same command resumes here (finished lookups are cached)
                raise RuntimeError(
                    f"{self.name} lookups failed for {len(failed)} queries (e.g. {failed[0]!r}); "
                    "stopping without writing this shard. Rerun the same command later to resume."
                )
        return [self.cache.get(q) or [] for q in queries]

    def retrieve(self, queries: list[str], questions: list[str]) -> list[dict]:
        docs = self._docs(queries)
        fallback = [not d for d in docs]
        idx = [i for i, f in enumerate(fallback) if f]
        if idx:  # the model's query found nothing: search with the question itself
            for i, d in zip(idx, self._docs([questions[i] for i in idx])):
                docs[i] = d
        out = []
        for q, question, d, fb in zip(queries, questions, docs, fallback):
            passage, title = select_passage(d, q, question, self.passage_words)
            out.append({"title": title, "passage": passage, "retrieval_fallback": fb, "n_docs": len(d)})
        return out


class WikipediaRetriever(Retriever):
    """MediaWiki full-text search. One request gives the top pages with their intros; then the full
    text of the best `full_pages` pages is fetched (one request each), because many answers (most of
    NQ's) are further down the article than the intro."""

    name = "wikipedia"
    API = "https://en.wikipedia.org/w/api.php"
    MAX_ARTICLE_CHARS = 40000

    def __init__(self, k_docs, passage_words, cache_dir, user_agent, workers=1, pause=0.1, full_pages=2,
                 cache_suffix=""):
        self.full_pages = full_pages
        super().__init__(k_docs, passage_words, cache_dir, cache_suffix)
        self.user_agent, self.workers, self.pause, self.local = user_agent, workers, pause, threading.local()
        if "@" not in user_agent:
            print("[warn] Wikipedia throttles clients without contact info: pass --user-agent with your email",
                  file=sys.stderr)

    def cache_tag(self):
        return f"{self.name}_k{self.k}_full{self.full_pages}"

    def _session(self):
        import requests

        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["User-Agent"] = self.user_agent
        return self.local.session

    def _get(self, params: dict):
        """One API call with polite retries; the parsed JSON, or None if it keeps failing."""
        params = {"action": "query", "format": "json", "formatversion": "2", "maxlag": 5, **params}
        for attempt in range(8):
            try:
                r = self._session().get(self.API, params=params, timeout=30)
                if r.status_code == 429 or r.status_code >= 500:
                    # rate limited / overloaded: wait as long as the server asks (or back off)
                    wait = _retry_after(r.headers.get("Retry-After")) or min(120.0, 5.0 * 2 ** attempt)
                    if attempt >= 1:
                        print(f"[wiki] HTTP {r.status_code}, waiting {wait:.0f}s", file=sys.stderr, flush=True)
                    time.sleep(wait)
                    continue
                data = r.json()
                if "error" in data:
                    if data["error"].get("code") == "maxlag":
                        time.sleep(_retry_after(r.headers.get("Retry-After")) or 5.0)
                        continue
                    raise RuntimeError(data["error"].get("info", data["error"]))
                if self.pause:
                    time.sleep(self.pause)
                return data
            except Exception as e:  # network errors, bad JSON, API errors
                if attempt == 7:
                    print(f"[warn] wikipedia request failed ({e})", file=sys.stderr)
                    return None
                time.sleep(min(60.0, 2.0 ** attempt))
        return None

    @staticmethod
    def _pages(data):
        pages = data.get("query", {}).get("pages", [])
        if isinstance(pages, dict):  # formatversion=1 layout
            pages = list(pages.values())
        return sorted(pages, key=lambda p: p.get("index", 0))

    def _fetch(self, query: str):
        query = re.sub(r"[\"“”]|(?<!\w)'|'(?!\w)", " ", query)  # quotes make the search too strict
        query = " ".join(query.split())[:280]
        data = self._get({
            "generator": "search", "gsrsearch": query, "gsrlimit": self.k, "gsrnamespace": 0,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": self.k,
        })
        if data is None:
            print(f"[warn] wikipedia lookup failed for {query!r}", file=sys.stderr)
            return None
        docs = [[p.get("title", ""), p.get("extract") or ""] for p in self._pages(data)]
        for doc in docs[: self.full_pages]:
            full = self._get({"prop": "extracts", "explaintext": 1, "titles": doc[0]})
            if full is None:
                print(f"[warn] wikipedia article fetch failed for {doc[0]!r}", file=sys.stderr)
                return None
            pages = self._pages(full)
            text = (pages[0].get("extract") or "") if pages else ""
            # keep prose and list lines, drop section headings ("History", "See also", ...)
            text = "\n".join(line for line in text.split("\n") if len(line.split()) >= 4)
            if text:
                doc[1] = text[: self.MAX_ARTICLE_CHARS]
        return docs

    def fetch_many(self, queries):
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._fetch, queries))


class PyseriniRetriever(Retriever):
    """Offline BM25 (the model was trained with BM25 passages too)."""

    name = "pyserini"

    def __init__(self, index, k_docs, passage_words, cache_dir, threads=8, cache_suffix=""):
        self.index = index
        super().__init__(k_docs, passage_words, cache_dir, cache_suffix)
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(index) if Path(index).is_dir() else LuceneSearcher.from_prebuilt_index(index)
        self.threads = threads

    def cache_tag(self):
        return f"pyserini_{re.sub(r'[^A-Za-z0-9_.-]', '_', Path(self.index).name)}_k{self.k}"

    def fetch_many(self, queries):
        qids = [str(i) for i in range(len(queries))]
        hits = self.searcher.batch_search(queries, qids, k=self.k, threads=self.threads)
        return [
            [list(parse_pyserini_raw(self.searcher.doc(h.docid).raw())) for h in hits.get(qid, [])]
            for qid in qids
        ]


def build_retriever(args):
    suffix = f"_w{args.worker_id}" if args.num_workers > 1 else ""
    if args.retriever == "none":
        return None
    if args.retriever == "wikipedia":
        return WikipediaRetriever(args.k_docs, args.passage_words, args.out_dir, args.user_agent, args.wiki_workers,
                                  full_pages=args.wiki_full_pages, cache_suffix=suffix)
    if args.retriever == "pyserini":
        return PyseriniRetriever(args.pyserini_index, args.k_docs, args.passage_words, args.out_dir,
                                 cache_suffix=suffix)
    raise ValueError(args.retriever)


# --------------------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------------------


def find_blocks(model):
    """The transformer blocks: the longest nn.ModuleList of identical modules
    (QueryLM's modeling_nanochat.py does not return hidden states, so we hook the blocks)."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) > 1 and len({type(m) for m in mod}) == 1:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("could not find the transformer blocks (an nn.ModuleList of identical modules)")
    return best


def make_batches(lengths, max_tokens, max_bs):
    """Length-sorted batches with at most max_tokens padded tokens and max_bs sequences each."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and (new_max * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            out.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        out.append(cur)
    return out


def _oom_safe(fn, batch):
    try:
        return fn(batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(batch) // 2
        return _oom_safe(fn, batch[:h]) + _oom_safe(fn, batch[h:])


def run_batched(fn, items, lengths, max_tokens, max_bs):
    """fn(list of items) -> list of results; batches by length and halves a batch on CUDA OOM."""
    results = [None] * len(items)
    for b in make_batches(lengths, max_tokens, max_bs):
        for i, r in zip(b, _oom_safe(fn, [items[i] for i in b])):
            results[i] = r
    return results


class QueryLM:
    def __init__(self, name, revision, device, dtype, kv_cache=True):
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

        # tokenizer.json directly, like collect_datasets.py (no trust_remote_code prompt)
        self.tok = PreTrainedTokenizerFast.from_pretrained(name, revision=revision)
        if self.tok.eos_token is None:
            self.tok.eos_token = "<|endoftext|>"
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, trust_remote_code=True, torch_dtype=dtype
        ).to(device).eval()
        self.device, self.kv_cache = device, kv_cache
        self.commit = getattr(self.model.config, "_commit_hash", None)

        self.special = {}
        for s in (Q_OPEN, Q_CLOSE, R_OPEN, R_CLOSE):
            ids = self.tok(s, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise RuntimeError(f"the tokenizer splits {s!r} into {ids}: the search tokens are missing")
            self.special[s] = ids[0]
            if ids[0] != EXPECTED_IDS[s]:
                print(f"[warn] {s} has id {ids[0]}, the model card says {EXPECTED_IDS[s]}", file=sys.stderr)
        self.answer_first_id = self.tok(ANSWER_CUE, add_special_tokens=False).input_ids[0]
        self.blocks_path, self.blocks = find_blocks(self.model)
        self.n_layers = len(self.blocks)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def pad_left(self, seqs):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, T - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def forward(self, ids, mask):
        """Plain forward pass; positions count from the first real token of each padded row."""
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        return self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)

    @torch.inference_mode()
    def features(self, seqs, layers):
        """Next-token statistics and per-layer hidden states at the last prompt token."""
        captured = {}

        def hook_for(layer):
            def hook(_module, _inputs, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                captured[layer] = h[:, -1, :].float()  # left padding: -1 is the real last token

            return hook

        handles = [self.blocks[l].register_forward_hook(hook_for(l)) for l in layers]
        try:
            ids, mask = self.pad_left(seqs)
            logits = self.forward(ids, mask).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()
        logp = torch.log_softmax(logits, -1)
        p = logp.exp()
        entropy = -(p * logp).nan_to_num().sum(-1)
        top_p, top_i = p.topk(5, -1)
        hidden = torch.stack([captured[l] for l in layers], 1).cpu().numpy().astype(np.float16)
        out = []
        for b in range(len(seqs)):
            out.append(
                (
                    {
                        "p_web_query": p[b, self.special[Q_OPEN]].item(),
                        "p_answer": p[b, self.answer_first_id].item(),
                        "entropy": entropy[b].item(),
                        "top5": [
                            [self.tok.decode([i]), round(v, 4)] for i, v in zip(top_i[b].tolist(), top_p[b].tolist())
                        ],
                    },
                    hidden[b],
                )
            )
        return out

    @torch.inference_mode()
    def generate(self, seqs, max_new_tokens, stop_id, banned=()):
        """Greedy continuation. Returns the new tokens up to (not including) stop_id / padding,
        their log-probabilities, whether stop_id was produced, and the first-step entropy."""
        ids, mask = self.pad_left(seqs)
        kw = dict(
            input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, eos_token_id=stop_id, pad_token_id=self.pad_id,
            use_cache=self.kv_cache, return_dict_in_generate=True, output_scores=True,
        )
        if banned:
            kw["bad_words_ids"] = [[b] for b in banned]
        out = self.model.generate(**kw)
        new = out.sequences[:, ids.shape[1]:].tolist()
        logp = torch.log_softmax(torch.stack(out.scores, 1).float(), -1)  # (B, steps, V)
        res = []
        for b, toks in enumerate(new):
            n, stopped = len(toks), False
            for k, t in enumerate(toks):
                if t == stop_id or t == self.pad_id:
                    n, stopped = k, t == stop_id
                    break
            lps = [logp[b, k, toks[k]].item() for k in range(min(n, logp.shape[1]))]
            p0 = logp[b, 0]
            first_entropy = -(p0.exp() * p0).nan_to_num().sum().item()
            res.append({"ids": toks[:n], "lps": lps, "stopped": stopped, "first_entropy": first_entropy})
        return res

    def answer_from(self, gen: dict) -> dict:
        """First line of a generated answer, as in the model card, plus its mean log-prob."""
        text = self.tok.decode(gen["ids"], skip_special_tokens=True).split("\n")[0].strip()
        k = next((i for i, t in enumerate(gen["ids"]) if "\n" in self.tok.decode([t])), len(gen["ids"]))
        lps = gen["lps"][: max(k, 1)]
        return {
            "answer": text,
            "mean_logprob": float(np.mean(lps)) if lps else None,
            "first_token_entropy": gen["first_entropy"],
        }

    @torch.inference_mode()
    def target_nll(self, pairs):
        """Mean negative log-likelihood of each target given its prefix: [(prefix_ids, target_ids)]."""
        seqs = [p + t for p, t in pairs]
        ids, mask = self.pad_left(seqs)
        logits = self.forward(ids, mask).logits
        M = max(len(t) for _, t in pairs)
        lp = torch.log_softmax(logits[:, -M - 1:-1, :].float(), -1)
        tok_lp = lp.gather(-1, ids[:, -M:].unsqueeze(-1)).squeeze(-1)  # (B, M)
        return [(-tok_lp[b, M - len(t):].mean().item() if t else None) for b, (_, t) in enumerate(pairs)]


# --------------------------------------------------------------------------------------
# labelling one batch of rows
# --------------------------------------------------------------------------------------


def label_rows(lm: QueryLM, retriever, rows, args, layers):
    n = len(rows)
    bt, bs = args.max_batch_tokens, args.max_batch_size
    modes = [grading_mode(r) for r in rows]
    questions = [format_question(r) for r in rows]
    gidx = [i for i in range(n) if modes[i] != "long"]
    no_search_answer = lambda b: lm.generate(b, ANSWER_MAX_NEW, lm.eos_id, banned=[lm.special[Q_OPEN]])  # noqa: E731

    # 1) router features at the decision point
    ids_dec = [lm.encode(decision_prompt(q)) for q in questions]
    feats = run_batched(lambda b: lm.features(b, layers), ids_dec, [len(x) for x in ids_dec], bt, bs)

    # 2) answer without search (only where an answer can be graded)
    ids_cb = [lm.encode(decision_prompt(q) + ANSWER_CUE) for q in questions]
    gen = run_batched(no_search_answer, [ids_cb[i] for i in gidx], [len(ids_cb[i]) for i in gidx], bt, bs)
    cb = {i: lm.answer_from(g) for i, g in zip(gidx, gen)}

    # 3) query -> retrieval -> answer with search
    if retriever is not None:
        ids_q = [lm.encode(decision_prompt(q) + Q_OPEN) for q in questions]
        gen_q = run_batched(
            lambda b: lm.generate(b, QUERY_MAX_NEW, lm.special[Q_CLOSE]), ids_q, [len(x) for x in ids_q], bt, bs
        )
        queries, qinfo = [], []
        for i, g in enumerate(gen_q):
            text = clean_text(lm.tok.decode(g["ids"], skip_special_tokens=True))
            queries.append(text or short_query(questions[i]))
            qinfo.append({"query_closed": g["stopped"], "query_fallback": not text})
        ret = retriever.retrieve(queries, [short_query(q) for q in questions])
        ids_s = [lm.encode(search_answer_prompt(questions[i], queries[i], ret[i]["passage"])) for i in range(n)]
        gen = run_batched(no_search_answer, [ids_s[i] for i in gidx], [len(ids_s[i]) for i in gidx], bt, bs)
        sa = {i: lm.answer_from(g) for i, g in zip(gidx, gen)}

    # 4) loss of the gold answer without / with the passage
    targets = [lm.encode(" " + gold_text(r))[: args.max_target_tokens] for r in rows]
    pairs = list(zip(ids_cb, targets))
    nll_cb = run_batched(lm.target_nll, pairs, [len(a) + len(b) for a, b in pairs], bt, bs)
    nll_s = [None] * n
    if retriever is not None:
        pairs = list(zip(ids_s, targets))
        nll_s = run_batched(lm.target_nll, pairs, [len(a) + len(b) for a, b in pairs], bt, bs)

    # 5) assemble
    out_rows = []
    for i, r in enumerate(rows):
        f, _ = feats[i]
        row = {
            "id": r["id"],
            "source": r["source"],
            "source_prior": bool(r.get("needs_search")),
            "grading": modes[i],
            "question": questions[i][:500],
            "gold": r["answers"][:10] if modes[i] != "long" else None,
            "router_features": f,
            "no_search": None,
            "search": None,
        }
        if i in cb:
            ok, exact = grade(r, cb[i]["answer"])
            row["no_search"] = {**cb[i], "correct": ok, "exact": exact}
        if retriever is not None:
            s = {"query": queries[i], **qinfo[i], **ret[i]}
            if i in sa:
                ok, exact = grade(r, sa[i]["answer"])
                s.update({**sa[i], "correct": ok, "exact": exact})
            row["search"] = s
        gain = None if nll_cb[i] is None or nll_s[i] is None else nll_cb[i] - nll_s[i]
        row["nll"] = {"no_search": nll_cb[i], "with_search": nll_s[i], "gain": gain, "n_target_tokens": len(targets[i])}
        row["outcome"], row["label"] = outcome_and_label(row, args.gain_threshold)
        out_rows.append(row)
    hidden = np.stack([feats[i][1] for i in range(n)]) if n else None
    return out_rows, hidden


# --------------------------------------------------------------------------------------
# splits, shards, summary
# --------------------------------------------------------------------------------------


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_rows(rows, sources, limit):
    if sources:
        rows = [r for r in rows if r["source"] in sources]
    if limit:
        taken = Counter()
        keep = []
        for r in rows:
            if taken[r["source"]] < limit:
                taken[r["source"]] += 1
                keep.append(r)
        rows = keep
    return rows


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def shard_paths(args, split, n_rows, shard_size=None):
    shard_dir = Path(args.out_dir) / "shards" / split
    n_shards = math.ceil(n_rows / (shard_size or args.shard_size))
    return shard_dir, [(shard_dir / f"{s:05d}.jsonl", shard_dir / f"{s:05d}.npy") for s in range(n_shards)]


def label_split(lm, retriever, split, rows, args, layers, cfg):
    """Label this worker's shards of one split (worker w of N takes shards w, w+N, w+2N, ...)."""
    shard_dir, paths = shard_paths(args, split, len(rows))
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg, "n": len(rows), "ids_sha1": sha1("\n".join(r["id"] for r in rows)), "shard_size": args.shard_size,
    }
    mpath = shard_dir / "manifest.json"
    if mpath.exists():
        if json.loads(mpath.read_text()) != manifest:
            raise SystemExit(
                f"{shard_dir} holds results of a different run (other data, --limit-per-source, --sources "
                f"or model/retriever settings). Use another --out-dir, or delete that folder to start over."
            )
    else:
        mpath.write_text(json.dumps(manifest, indent=1))

    ss = args.shard_size
    mine = [s for s in range(len(paths)) if s % args.num_workers == args.worker_id]
    todo = [s for s in mine if not (paths[s][0].exists() and paths[s][1].exists())]
    who = f" (worker {args.worker_id + 1}/{args.num_workers})" if args.num_workers > 1 else ""
    print(f"[{split}]{who}: {len(mine) - len(todo)}/{len(mine)} of my shards already done", flush=True)
    t_start, done_now = time.time(), 0
    for k, s in enumerate(todo):
        jl, npy = paths[s]
        t0 = time.time()
        chunk = rows[s * ss:(s + 1) * ss]
        out_rows, hidden = label_rows(lm, retriever, chunk, args, layers)
        np.save(shard_dir / f"{s:05d}.tmp.npy", hidden)
        os.replace(shard_dir / f"{s:05d}.tmp.npy", npy)
        tmp = shard_dir / f"{s:05d}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, jl)  # the .jsonl appears last: its presence marks a finished shard
        done_now += len(chunk)
        rate = done_now / (time.time() - t_start)
        left = sum(len(rows[x * ss:(x + 1) * ss]) for x in todo[k + 1:])
        print(
            f"[{split}]{who} shard {s + 1}/{len(paths)}: {len(chunk)} rows in {time.time() - t0:.0f}s "
            f"({rate:.2f} rows/s, ~{left / max(rate, 1e-9) / 60:.0f} min left for this worker)",
            flush=True,
        )
        if args.show_examples and done_now == len(chunk):
            show_examples(out_rows, args.show_examples)


def merge_split(split, rows, args):
    """Combine the shards of a split into {split}.jsonl + {split}_hidden.npy.
    Returns the merged rows, or None if some shards are still missing (another worker is busy)."""
    mpath = Path(args.out_dir) / "shards" / split / "manifest.json"
    if not mpath.exists():
        return None
    manifest = json.loads(mpath.read_text())
    if manifest["n"] != len(rows) or manifest["ids_sha1"] != sha1("\n".join(r["id"] for r in rows)):
        raise SystemExit(f"the shards of '{split}' were made from other questions (check --data-dir, "
                         "--sources and --limit-per-source)")
    shard_dir, paths = shard_paths(args, split, len(rows), manifest["shard_size"])  # the run's own shard size
    missing = [jl.name for jl, npy in paths if not (jl.exists() and npy.exists())]
    if missing:
        return None
    out_dir = Path(args.out_dir)
    tag = f".tmp{os.getpid()}"  # two workers finishing together: each writes its own temp file, then renames
    merged = []
    for jl, _ in paths:  # outcome/label recomputed with the current rules and threshold
        for r in read_jsonl(jl):
            r["outcome"], r["label"] = outcome_and_label(r, args.gain_threshold)
            merged.append(r)
    tmp_jl = out_dir / f"{split}.jsonl{tag}"
    with open(tmp_jl, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if merged:
        first = np.load(paths[0][1], mmap_mode="r")
        tmp_npy = out_dir / f"{split}_hidden{tag}.npy"
        mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float16, shape=(len(merged), *first.shape[1:]))
        pos = 0
        for _, npy in paths:
            h = np.load(npy)
            mm[pos:pos + len(h)] = h
            pos += len(h)
        mm.flush()
        if not np.isfinite(mm[: min(len(merged), 2000)]).all():
            print(f"[warn] {split}_hidden.npy has inf/nan values (float16 overflow?)", file=sys.stderr)
        del mm
        os.replace(tmp_npy, out_dir / f"{split}_hidden.npy")
    os.replace(tmp_jl, out_dir / f"{split}.jsonl")
    return merged


def merge_all(args, split_rows, cfg):
    """Merge every split if all shards exist; write summary.json. Returns False if work is still missing."""
    merged = {}
    for split, rows in split_rows.items():
        m = merge_split(split, rows, args)
        if m is None:
            return False
        merged[split] = m
    summary = {"config": cfg, "prompt_format": {"shots": SHOTS, "decision": "Question: {q}\\n", "answer": ANSWER_CUE}}
    for split, m in merged.items():
        summary[split] = summarize(m)
        print_summary(split, summary[split])
    tmp = Path(args.out_dir) / f"summary.json.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, Path(args.out_dir) / "summary.json")
    print(f"\nwrote {', '.join(f'{s}.jsonl' for s in merged)}, *_hidden.npy and summary.json to {args.out_dir}/")
    return True


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 4) if xs else None


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    out = {}
    for src, rs in sorted(by.items()):
        graded = [r for r in rs if r["grading"] != "long"]
        gains = defaultdict(list)
        for r in rs:
            gains[r["outcome"]].append(r["nll"]["gain"])
        out[src] = {
            "n": len(rs),
            "acc_no_search": _mean([float(r["no_search"]["correct"]) for r in graded if r["no_search"]]),
            "acc_with_search": _mean([float(r["search"]["correct"]) for r in graded if r["search"]]),
            "outcomes": dict(Counter(r["outcome"] for r in rs).most_common()),
            "labels": {("null" if k is None else str(k)): v for k, v in Counter(r["label"] for r in rs).items()},
            "p_web_query_mean": _mean([r["router_features"]["p_web_query"] for r in rs]),
            "p_web_query_median": _median([r["router_features"]["p_web_query"] for r in rs]),
            "query_closed_rate": _mean([float(r["search"]["query_closed"]) for r in rs if r["search"]]),
            "loss_gain_median_by_outcome": {o: _median(g) for o, g in gains.items()},
        }
    return out


def print_summary(split, summ):
    def pct(x):
        return "   -" if x is None else f"{100 * x:4.0f}"

    print(f"\n[{split}]  accuracy in %, outcome counts, label counts")
    hdr = (f"{'source':<10}{'n':>6}{'acc_no':>8}{'acc_srch':>9}{'knows':>7}{'fixes':>7}{'both_wr':>8}"
           f"{'hurts':>7}{'lab=0':>7}{'lab=1':>7}{'null':>6}{'P(WQ)':>8}")
    print(hdr + "\n" + "-" * len(hdr))
    for src, s in summ.items():
        o, lab = s["outcomes"], s["labels"]
        pwq = s["p_web_query_mean"]
        print(
            f"{src:<10}{s['n']:>6}{pct(s['acc_no_search']):>8}{pct(s['acc_with_search']):>9}"
            f"{o.get('knows_it', 0):>7}{o.get('search_fixes_it', 0):>7}"
            f"{o.get('both_wrong', 0) + o.get('both_wrong_no_lookup', 0):>8}{o.get('knows_it_search_hurts', 0):>7}"
            f"{lab.get('0', 0):>7}{lab.get('1', 0):>7}{lab.get('null', 0):>6}"
            f"{'-' if pwq is None else f'{pwq:.3f}':>8}"
        )


def show_examples(rows, k):
    seen = Counter()
    for r in rows:
        if seen[r["source"]] >= k:
            continue
        seen[r["source"]] += 1
        f = r["router_features"]
        print(f"\n--- {r['id']} ({r['source']}) -> {r['outcome']}, label {r['label']}")
        print(f"  question : {r['question'][:200]}")
        if r["gold"]:
            print(f"  gold     : {r['gold'][:3]}")
        print(f"  P(<WEB_QUERY>)={f['p_web_query']:.3f}  P(Answer)={f['p_answer']:.3f}  top5={f['top5']}")
        if r["no_search"]:
            print(f"  no search: {r['no_search']['answer']!r}  correct={r['no_search']['correct']}")
        if r["search"]:
            s = r["search"]
            print(f"  query    : {s['query']!r}  (closed={s['query_closed']})")
            print(f"  passage  : {s['passage'][:200]!r}")
            if "answer" in s:
                print(f"  w/ search: {s['answer']!r}  correct={s['correct']}")
        nll = r["nll"]
        if nll["gain"] is not None:
            print(f"  gold-answer loss: {nll['no_search']:.2f} -> {nll['with_search']:.2f} (gain {nll['gain']:+.2f})")


# --------------------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------------------

SELF_CHECK_ROWS = [
    {"id": "check-0", "source": "popqa", "needs_search": True, "prompt": "What is the capital of Australia?",
     "answers": ["Canberra"]},
    {"id": "check-1", "source": "nq_open", "needs_search": True,
     "prompt": "who directed the film stalker released in 1979", "answers": ["Andrei Tarkovsky", "Tarkovsky"]},
    {"id": "check-2", "source": "trivia_qa", "needs_search": True,
     "prompt": "What is the capital city of Burkina Faso?", "answers": ["Ouagadougou"]},
    {"id": "check-3", "source": "gsm8k", "needs_search": False,
     "prompt": "Tom has 3 boxes with 4 apples in each box. He eats 2 apples. How many apples are left?",
     "answers": ["10"]},
]


def self_check(lm, retriever, args, layers):
    rows, hidden = label_rows(lm, retriever, SELF_CHECK_ROWS, args, layers)
    show_examples(rows, 10)
    print(f"\nhidden states: {hidden.shape} (questions, layers, d_model) from '{lm.blocks_path}'")

    # Left padding and the KV cache are the parts most likely to break with custom model code:
    # the same prompt must give the same result alone, padded inside a batch, and without the cache.
    q = lm.encode(decision_prompt(format_question(SELF_CHECK_ROWS[0])) + ANSWER_CUE)
    longer = lm.encode(decision_prompt(format_question(SELF_CHECK_ROWS[3])) + ANSWER_CUE)
    ban = [lm.special[Q_OPEN]]
    alone = lm.generate([q], ANSWER_MAX_NEW, lm.eos_id, ban)[0]["ids"]
    padded = lm.generate([q, longer], ANSWER_MAX_NEW, lm.eos_id, ban)[0]["ids"]
    f_alone = lm.features([q], layers[:1])[0][0]["p_answer"]
    f_padded = lm.features([q, longer], layers[:1])[0][0]["p_answer"]
    ok_pad = alone == padded and abs(f_alone - f_padded) < 0.02
    print(f"\nbatching with left padding: {'OK' if ok_pad else 'MISMATCH'}")
    if not ok_pad:
        print("  alone :", repr(lm.tok.decode(alone)), f"P(Answer)={f_alone:.4f}")
        print("  padded:", repr(lm.tok.decode(padded)), f"P(Answer)={f_padded:.4f}")
        print("  -> run with --max-batch-size 1 (slower, but correct)")
    kv, lm.kv_cache = lm.kv_cache, not lm.kv_cache
    other = lm.generate([q], ANSWER_MAX_NEW, lm.eos_id, ban)[0]["ids"]
    lm.kv_cache = kv
    print(f"KV cache on/off give the same answer: {'OK' if other == alone else 'MISMATCH'}")
    if other != alone:
        print("  -> if answers look broken, run with --no-kv-cache")


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def pick_device_dtype(device_arg, dtype_arg):
    device = device_arg if device_arg != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype_arg == "auto":
        if device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8:
            dtype = torch.bfloat16  # A100, L4, RTX 30xx and newer
        else:
            dtype = torch.float32  # T4 / V100 have no native bf16; fp16 may overflow
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_arg]
    return device, dtype


def parse_layers(spec, n_layers):
    if spec == "all":
        return list(range(n_layers))
    layers = sorted({int(x) - 1 for x in spec.split(",")})  # 1-based on the command line
    if layers[0] < 0 or layers[-1] >= n_layers:
        raise SystemExit(f"--layers must be between 1 and {n_layers}")
    return layers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="output folder of collect_datasets.py")
    ap.add_argument("--out-dir", default="labels")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--sources", nargs="+", default=None, help="only these sources (default: all)")
    ap.add_argument("--limit-per-source", type=int, default=0, help="first N rows per source and split (pilot)")
    ap.add_argument("--self-check", action="store_true", help="run 4 built-in questions, print everything, exit")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--revision", default="main", help="pin a commit hash for reproducibility")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--no-kv-cache", action="store_true", help="slower generation, for debugging")
    ap.add_argument("--retriever", default="wikipedia", choices=["wikipedia", "pyserini", "none"])
    ap.add_argument("--k-docs", type=int, default=3, help="documents fetched per query")
    ap.add_argument("--passage-words", type=int, default=100, help="length of the inserted passage")
    ap.add_argument("--wiki-workers", type=int, default=1, help="parallel Wikipedia requests (1 = polite)")
    ap.add_argument("--wiki-full-pages", type=int, default=2,
                    help="top pages whose whole article is searched for the passage (0 = intros only)")
    ap.add_argument(
        "--user-agent",
        default="querylm-when-to-search/0.1 (EPFL student project)",
        help="Wikimedia asks for a descriptive User-Agent with contact info, e.g. add your email",
    )
    ap.add_argument("--pyserini-index", default="wikipedia-dpr-100w", help="prebuilt index name or local path")
    ap.add_argument("--layers", default="all", help="hidden layers to store, 'all' or e.g. 6,12,18,24 (1-based)")
    ap.add_argument("--max-target-tokens", type=int, default=48, help="gold-answer tokens scored for the loss gain")
    ap.add_argument("--gain-threshold", type=float, default=0.5,
                    help="nats/token of loss gain that marks a long-form question as 'search' (label 1)")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--max-batch-tokens", type=int, default=8192, help="padded tokens per forward pass")
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--show-examples", type=int, default=2, help="examples per source printed after the first shard")
    ap.add_argument("--num-workers", type=int, default=1, help="parallel jobs sharing the work")
    ap.add_argument("--worker-id", type=int, default=0, help="this job's number, 0 .. num-workers-1")
    ap.add_argument("--merge-only", action="store_true", help="only combine finished shards (no model, no GPU work)")
    args = ap.parse_args(argv)
    if not 0 <= args.worker_id < args.num_workers:
        raise SystemExit("--worker-id must be between 0 and --num-workers - 1")

    def load_split_rows():
        out = {}
        for split in args.splits:
            path = Path(args.data_dir) / f"{split}.jsonl"
            if not path.exists():
                raise SystemExit(f"{path} not found: run collect_datasets.py first (or pass --data-dir)")
            out[split] = select_rows(read_jsonl(path), args.sources, args.limit_per_source)
        return out

    if args.merge_only:
        if not merge_all(args, load_split_rows(), {"merged_by": "--merge-only"}):
            raise SystemExit("some shards are missing: a labeling job has not finished yet")
        return

    device, dtype = pick_device_dtype(args.device, args.dtype)
    if device == "cpu":
        print("[warn] no GPU found: this will be very slow (fine for --self-check only)", file=sys.stderr)
    print(f"loading {args.model}@{args.revision} on {device} ({str(dtype).replace('torch.', '')}) ...", flush=True)
    lm = QueryLM(args.model, args.revision, device, dtype, kv_cache=not args.no_kv_cache)
    layers = parse_layers(args.layers, lm.n_layers)
    print(f"  commit {lm.commit}, {lm.n_layers} blocks at '{lm.blocks_path}', search ids {list(lm.special.values())}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    retriever = build_retriever(args)

    if args.self_check:
        self_check(lm, retriever, args, layers)
        return

    cfg = {
        "model": args.model, "revision": args.revision, "commit": lm.commit, "retriever": args.retriever,
        "pyserini_index": args.pyserini_index if args.retriever == "pyserini" else None,
        "k_docs": args.k_docs, "passage_words": args.passage_words, "layers": [l + 1 for l in layers],
        "wiki_full_pages": args.wiki_full_pages if args.retriever == "wikipedia" else None,
        "max_target_tokens": args.max_target_tokens, "shots_sha1": sha1(SHOTS),
    }
    (Path(args.out_dir) / "hidden_layers.json").write_text(json.dumps({
        "layers_1based": [l + 1 for l in layers],
        "position": "last token of SHOTS + 'Question: {q}\\n' (where the model chooses 'Answer:' or <WEB_QUERY>)",
        "module_list": lm.blocks_path,
        "dtype": "float16",
    }, indent=1))

    split_rows = load_split_rows()
    for split, rows in split_rows.items():
        print(f"\n[{split}] {len(rows)} rows: {dict(Counter(r['source'] for r in rows))}", flush=True)
        label_split(lm, retriever, split, rows, args, layers, cfg)
    if not merge_all(args, split_rows, cfg):
        print("\nmy shards are done; other workers are still running. The last one to finish merges the "
              "results (or run with --merge-only once all jobs are done).")

if __name__ == "__main__":
    main()
