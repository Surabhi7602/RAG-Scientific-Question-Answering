"""RRF fusion. Expected values are worked out by hand with k = 60."""
import pytest

from rag.retrieval.fusion import drop_zero_scores, fuse, rrf
from rag.schema import Ranking


def test_worked_example():
    # BM25: A, B, C   dense: B, D, A
    # A = 1/61 + 1/63, B = 1/62 + 1/61, C = 1/63, D = 1/62  ->  B, A, D, C
    fused = rrf([["A", "B", "C"], ["B", "D", "A"]])
    assert [cid for cid, _ in fused] == ["B", "A", "D", "C"]
    scores = dict(fused)
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["C"] == pytest.approx(1 / 63)
    assert scores["D"] == pytest.approx(1 / 62)


def test_spice_ai_worked_example():
    # spice.ai/learn/reciprocal-rank-fusion: vector A, C, D, B, ...; BM25 B, _, C, _, A
    # expected B 0.03202 > C 0.03200 > A 0.03177 > D 0.01587
    vector = ["A", "C", "D", "B", "o1"]
    bm25 = ["B", "o2", "C", "o3", "A"]
    scores = dict(rrf([vector, bm25]))
    assert sorted("ABCD", key=lambda d: -scores[d]) == ["B", "C", "A", "D"]
    # the article sums already-rounded terms (0.01639 + 0.01538), so A is 0.031778 exactly
    for doc, expected in {"A": 0.03177, "B": 0.03202, "C": 0.03200, "D": 0.01587}.items():
        assert scores[doc] == pytest.approx(expected, abs=1e-5)


def test_chunk_in_one_list_gets_points_from_that_list_only():
    assert dict(rrf([["A"], []]))["A"] == pytest.approx(1 / 61)


def test_agreement_beats_a_single_first_place():
    # X is first in one list only; Y is second in both
    fused = rrf([["X", "Y"], ["Z", "Y"]])
    assert fused[0][0] == "Y"


def test_sorted_and_no_duplicates():
    fused = rrf([["A", "B", "C", "D"], ["D", "C", "B", "A"], ["B", "E"]])
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)
    assert len({cid for cid, _ in fused}) == len(fused) == 5


def test_drop_zero_scores_keeps_order_of_the_rest():
    r = Ranking("q", "bm25", [("A", 2.0), ("B", 0.5), ("C", 0.0), ("D", 0.0)], {"bm25": 1.0})
    assert drop_zero_scores(r).items == [("A", 2.0), ("B", 0.5)]


def test_fuse_cuts_to_depth_and_adds_latency():
    bm25 = Ranking("q", "bm25", [("A", 3.0), ("B", 2.0), ("C", 1.0)], {"bm25": 0.5})
    dense = Ranking("q", "dense", [("B", 0.9), ("D", 0.8), ("A", 0.7)], {"dense": 4.0})
    out = fuse([bm25, dense], depth=2)
    assert out.qid == "q" and out.system == "rrf"
    assert [cid for cid, _ in out.items] == ["B", "A"]
    assert set(out.latency_ms) == {"bm25", "dense", "rrf"}
    assert out.latency_ms["bm25"] == 0.5 and out.latency_ms["dense"] == 4.0


def test_fuse_rejects_rankings_for_different_questions():
    with pytest.raises(ValueError):
        fuse([Ranking("q1", "bm25", []), Ranking("q2", "dense", [])])
