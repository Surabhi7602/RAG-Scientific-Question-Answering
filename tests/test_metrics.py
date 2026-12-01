"""Hand-worked metric examples. Expected values are computed by hand, not by the code under test."""
import pytest

from rag.eval.metrics import evaluate, evidence_f1, ndcg_at_k, recall_at_k, reciprocal_rank
from rag.schema import Query, Ranking

G = lambda *sets: [frozenset(s) for s in sets]


def test_readme_diagram_example():
    # docs/schema.png: annotator 1 {s3:p0}, annotator 2 {s3:p0, s3:p1}; ranking s0:p1, s3:p0, f1
    gold = G({"s3:p0"}, {"s3:p0", "s3:p1"})
    ranked = ["s0:p1", "s3:p0", "f1"]
    assert recall_at_k(ranked, gold, 5) == 1.0  # annotator 1 fully found
    assert reciprocal_rank(ranked, gold) == 0.5


def test_best_annotator_not_average_or_union():
    gold = G({"a", "b"}, {"a"})
    ranked = ["a", "x", "y"]
    assert recall_at_k(ranked, gold, 3) == 1.0   # annotator 2; average would be 0.75, union 0.5


def test_partial_recall_is_a_fraction():
    gold = G({"a", "b"})
    assert recall_at_k(["a", "x"], gold, 2) == 0.5


def test_gold_at_rank_7():
    gold = G({"g"})
    ranked = ["x1", "x2", "x3", "x4", "x5", "x6", "g", "x8"]
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert recall_at_k(ranked, gold, 5) == 0.0
    assert recall_at_k(ranked, gold, 10) == 1.0
    assert reciprocal_rank(ranked, gold) == pytest.approx(1 / 7)


def test_gold_at_rank_1():
    gold = G({"g"})
    assert recall_at_k(["g", "x"], gold, 1) == 1.0
    assert reciprocal_rank(["g", "x"], gold) == 1.0


def test_gold_not_retrieved_and_empty_ranking():
    gold = G({"g"})
    for ranked in (["x", "y"], []):
        assert recall_at_k(ranked, gold, 10) == 0.0
        assert reciprocal_rank(ranked, gold) == 0.0


def test_mrr_uses_any_annotator():
    gold = G({"b"}, {"c"})
    assert reciprocal_rank(["x", "c", "b"], gold) == 0.5


def test_evidence_f1_one_gold_in_top5():
    # P = 1/5, R = 1/1 -> F1 = 2 * 0.2 * 1 / 1.2 = 1/3
    gold = G({"a"})
    assert evidence_f1(["a", "b", "c", "d", "e"], gold, 5) == pytest.approx(1 / 3)


def test_evidence_f1_best_annotator():
    # annotator 1 {a, x}: P = 1/5, R = 1/2 -> F1 = 2/7; annotator 2 {a}: F1 = 1/3 -> max = 1/3
    gold = G({"a", "x"}, {"a"})
    assert evidence_f1(["a", "b", "c", "d", "e"], gold, 5) == pytest.approx(1 / 3)


def test_evidence_f1_perfect_when_top_k_is_exactly_gold():
    # a paper with only 2 chunks: the top 5 is {a, b}, P = R = 1
    assert evidence_f1(["a", "b"], G({"a", "b"}), 5) == 1.0


def test_evidence_f1_only_top_k_counts():
    gold = G({"g"})
    assert evidence_f1(["x1", "x2", "x3", "x4", "x5", "g"], gold, 5) == 0.0
    assert evidence_f1([], gold, 5) == 0.0


def test_evaluate_skips_unanswerable_and_counts_missing_rankings():
    queries = [
        Query("q1", "qasper", "?", "p", G({"a"})),
        Query("q2", "qasper", "?", "p", []),          # unanswerable: skipped
        Query("q3", "qasper", "?", "p", G({"b"})),    # no ranking saved: scored as empty
    ]
    rankings = [Ranking("q1", "t", [("a", 1.0)], {"t": 2.0}), Ranking("q2", "t", [("z", 1.0)])]
    m = evaluate(rankings, queries, [1, 5], evidence_k=5)
    assert m["queries_evaluated"] == 2
    assert m["queries_missing_ranking"] == 1
    assert m["recall@1"] == 0.5 and m["mrr"] == 0.5
    assert m["evidence_f1@5"] == 0.5  # q1: top 5 is {a} = gold -> 1; q3: empty -> 0


def test_evaluate_reports_evidence_f1_only_when_asked():
    queries = [Query("q1", "scifact", "?", None, G({"a"}))]
    m = evaluate([Ranking("q1", "t", [("a", 1.0)])], queries, [1])
    assert "evidence_f1@5" not in m and "recall@1" in m


# nDCG@k (binary relevance): DCG = sum of 1/log2(rank+1) over gold in the top k, / ideal DCG.
def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b", "x"], G({"a", "b"}), 10) == pytest.approx(1.0)


def test_ndcg_single_gold_at_rank_2():
    assert ndcg_at_k(["x", "g"], G({"g"}), 10) == pytest.approx(1 / 1.5849625007)  # 1/log2(3)


def test_ndcg_two_gold_at_ranks_1_and_3():
    # DCG = 1 + 1/log2(4) = 1.5; ideal = 1 + 1/log2(3) = 1.6309
    assert ndcg_at_k(["a", "x", "b"], G({"a", "b"}), 10) == pytest.approx(1.5 / 1.6309297536)


def test_ndcg_ignores_gold_below_k_and_caps_ideal_at_k():
    assert ndcg_at_k(["x", "y", "g"], G({"g"}), 2) == 0.0
    # 3 gold but k=1: ideal is just rank 1, so a hit at rank 1 is perfect
    assert ndcg_at_k(["a"], G({"a", "b", "c"}), 1) == pytest.approx(1.0)


def test_ndcg_best_annotator():
    assert ndcg_at_k(["a", "x"], G({"x"}, {"a"}), 10) == pytest.approx(1.0)


def test_evaluate_reports_ndcg_only_when_asked():
    q = [Query("q1", "scifact", "claim", None, G({"g"}))]
    r = [Ranking("q1", "s", [("x", 2.0), ("g", 1.0)])]
    assert "ndcg@10" not in evaluate(r, q, [1])
    assert evaluate(r, q, [1], ndcg_k=10)["ndcg@10"] == pytest.approx(1 / 1.5849625007)


def test_latency_breakdown_reports_total_and_each_stage():
    from rag.eval.metrics import latency_breakdown

    out = latency_breakdown([{"bm25": 1.0, "rerank": 10.0}, {"bm25": 3.0, "rerank": 30.0}])
    assert out["mean"] == 22.0
    assert out["by_stage"]["bm25"]["mean"] == 2.0
    assert out["by_stage"]["rerank"]["median"] == 20.0
    assert list(out["by_stage"]) == ["bm25", "rerank"]
