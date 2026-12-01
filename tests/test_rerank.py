"""Cross-encoder reranking logic, with a fake model so the tests do not depend on the real one."""
import pytest

from rag.retrieval import rerank
from rag.retrieval.rerank import CrossEncoderReranker
from rag.schema import Query, Ranking

TEXTS = {
    "c1": "we report bleu on the test set",
    "c2": "we evaluate on the wmt14 dataset",
    "c3": "the weather was nice",
    "c4": "dataset statistics are in table 2",
    "c5": "we use the wmt14 dataset and the europarl dataset",
}


class FakeCrossEncoder:
    """Scores a pair by the number of shared words. Records how many pairs it scored."""
    scored = 0

    def __init__(self, name: str) -> None:
        pass

    def predict(self, pairs, **_):
        FakeCrossEncoder.scored += len(pairs)
        return [len(set(q.lower().replace("?", "").split()) & set(t.split())) for q, t in pairs]


@pytest.fixture
def reranker(monkeypatch):
    FakeCrossEncoder.scored = 0
    monkeypatch.setattr(rerank, "CrossEncoder", FakeCrossEncoder)
    return CrossEncoderReranker()


Q = Query("q", "qasper", "Which wmt14 dataset do they use?", "p", [])
FUSED = Ranking("q", "rrf", [("c1", 0.05), ("c3", 0.04), ("c2", 0.03), ("c4", 0.02), ("c5", 0.01)],
                {"bm25": 0.3, "dense": 4.0, "rrf": 0.1})


def test_top_n_reordered_by_model_score(reranker):
    # top 3 = c1, c3, c2. Shared words with the question: c1 0, c3 0, c2 2 ("wmt14", "dataset")
    out = reranker.rerank(Q, FUSED, TEXTS, top_n=3)
    assert [cid for cid, _ in out.items][:3] == ["c2", "c1", "c3"]


def test_items_below_top_n_keep_fused_order_and_are_not_scored(reranker):
    # c5 shares 3 words but is below top_n, so it is not rescored and stays after the head
    out = reranker.rerank(Q, FUSED, TEXTS, top_n=3)
    assert [cid for cid, _ in out.items][3:] == ["c4", "c5"]
    assert FakeCrossEncoder.scored == 3


def test_top_n_larger_than_list_reranks_everything(reranker):
    out = reranker.rerank(Q, FUSED, TEXTS, top_n=100)
    assert [cid for cid, _ in out.items][0] == "c5"  # 3 shared words: use, wmt14, dataset
    assert FakeCrossEncoder.scored == 5


def test_same_chunks_sorted_no_duplicates(reranker):
    out = reranker.rerank(Q, FUSED, TEXTS, top_n=3)
    ids = [cid for cid, _ in out.items]
    scores = [s for _, s in out.items]
    assert sorted(ids) == sorted(cid for cid, _ in FUSED.items)
    assert len(set(ids)) == len(ids)
    assert scores == sorted(scores, reverse=True)


def test_keeps_earlier_latency_and_adds_rerank(reranker):
    out = reranker.rerank(Q, FUSED, TEXTS, top_n=3)
    assert out.system == "hybrid" and out.qid == "q"
    assert set(out.latency_ms) == {"bm25", "dense", "rrf", "rerank"}
    assert out.latency_ms["dense"] == 4.0


def test_empty_ranking(reranker):
    out = reranker.rerank(Q, Ranking("q", "rrf", []), TEXTS, top_n=20)
    assert out.items == [] and FakeCrossEncoder.scored == 0
