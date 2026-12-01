"""SciFact (BEIR version): load from Hugging Face and convert to the shared schema.

Each abstract (title + text) is one chunk, and every claim searches the whole corpus.
BEIR's SciFact has no dev split, so we use its train queries (809) as our dev split for tuning
and its test queries (300) for final results. The corpus is the same 5,183 abstracts for both.
Relevance judgments (qrels) are binary, so each query has a single gold set.
"""
from collections import Counter

from datasets import load_dataset

from rag.schema import Chunk, Query

HF_ID = "BeIR/scifact"
HF_QRELS_ID = "BeIR/scifact-qrels"
# Pinned commits so everyone gets the same data (as for QASPER).
HF_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
HF_QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
HF_SPLIT = {"dev": "train", "test": "test"}


def load(split: str) -> tuple[dict[str, dict], dict[str, str], dict[str, set[str]]]:
    """Download (cached by HF) and return (corpus, queries, qrels) for split in dev|test.

    corpus:  {doc_id: {"title", "text"}}, the full corpus whatever the split
    queries: {qid: claim text}, only the split's queries
    qrels:   {qid: {relevant doc_id, ...}}
    """
    if split not in HF_SPLIT:
        raise ValueError(f"SciFact has splits {sorted(HF_SPLIT)}, not {split!r}")
    corpus_ds = load_dataset(HF_ID, "corpus", revision=HF_REVISION, split="corpus")
    queries_ds = load_dataset(HF_ID, "queries", revision=HF_REVISION, split="queries")
    qrels_ds = load_dataset(HF_QRELS_ID, revision=HF_QRELS_REVISION, split=HF_SPLIT[split])

    qrels: dict[str, set[str]] = {}
    for r in qrels_ds:
        if r["score"] > 0:  # SciFact scores are all 1; kept for safety
            # qrels store ids as ints, the corpus and queries as strings
            qrels.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    corpus = {r["_id"]: {"title": r["title"], "text": r["text"]} for r in corpus_ds}
    queries = {r["_id"]: r["text"] for r in queries_ds if r["_id"] in qrels}
    return corpus, queries, qrels


def chunk_id(doc_id: str) -> str:
    return f"scifact:{doc_id}"


def build(
    corpus: dict[str, dict], queries: dict[str, str], qrels: dict[str, set[str]],
) -> tuple[list[Chunk], list[Query], dict]:
    """One chunk per abstract; one query per claim with its relevant abstracts as gold."""
    chunks = [
        # BEIR convention: index the title together with the abstract
        Chunk(chunk_id(doc_id), doc_id, f"{d['title']} {d['text']}".strip(), "", "abstract")
        for doc_id, d in corpus.items()
    ]
    stats: Counter = Counter()
    out: list[Query] = []
    for qid, text in queries.items():
        rel = qrels.get(qid, set())
        missing = {d for d in rel if d not in corpus}
        stats["qrels_missing_doc"] += len(missing)
        gold = frozenset(chunk_id(d) for d in rel - missing)
        stats[f"queries_with_{len(gold)}_relevant"] += 1
        out.append(Query(
            qid=qid,
            dataset="scifact",
            text=text,
            scope_doc_id=None,  # claims search the whole corpus
            gold=[gold] if gold else [],
            meta={"answerable": bool(gold)},
        ))

    stats["docs"] = len(corpus)
    stats["chunks"] = len(chunks)
    stats["queries"] = len(out)
    stats["queries_answerable"] = sum(q.meta["answerable"] for q in out)
    stats["relevant_total"] = sum(len(q.gold[0]) for q in out if q.gold)
    return chunks, out, dict(sorted(stats.items()))
