"""BM25 behaviour on a tiny two-paper corpus."""
from rag.retrieval.bm25 import BM25Retriever
from rag.schema import Chunk, Query

CHUNKS = [
    Chunk("qasper:A:s0:p0", "A", "We train a transformer on the Europarl corpus.", "Intro"),
    Chunk("qasper:A:s1:p0", "A", "BLEU scores improve by two points over the baseline.", "Results"),
    Chunk("qasper:A:s1:p1", "A", "Ablations remove the pivot language.", "Results"),
    Chunk("qasper:B:s0:p0", "B", "We train a transformer on Europarl and report BLEU scores.", "Intro"),
]


def q(text: str, paper: str = "A") -> Query:
    return Query("q", "qasper", text, paper, [])


def built() -> BM25Retriever:
    r = BM25Retriever()
    r.build(CHUNKS)
    return r


def test_exact_chunk_text_ranks_itself_first():
    r = built()
    for c in CHUNKS:
        assert r.retrieve(q(c.text, c.doc_id), 10).items[0][0] == c.chunk_id


def test_scoped_to_own_paper():
    ids = [cid for cid, _ in built().retrieve(q("transformer Europarl BLEU scores"), 10).items]
    assert ids and all(cid.startswith("qasper:A:") for cid in ids)


def test_sorted_unique_and_at_most_k():
    r = built()
    for k in (1, 2, 10):
        items = r.retrieve(q("BLEU baseline pivot"), k).items
        scores = [s for _, s in items]
        assert len(items) <= k
        assert scores == sorted(scores, reverse=True)
        assert len({cid for cid, _ in items}) == len(items)


def test_stopword_only_query_returns_empty():
    assert built().retrieve(q("is the of a"), 10).items == []


def test_no_shared_words_scores_everything_zero():
    # "what" is not a bm25s stopword, so this is not stopword-only; it just matches nothing.
    items = built().retrieve(q("what"), 10).items
    assert items and all(s == 0 for _, s in items)


def test_records_latency():
    assert "bm25" in built().retrieve(q("BLEU"), 5).latency_ms
