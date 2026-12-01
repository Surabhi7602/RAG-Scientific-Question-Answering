"""Retrieval metrics for gold given as one set of chunk ids per annotator (see README, Evaluation notes).

- recall@k: fraction of an annotator's gold in the top k; best annotator wins.
- MRR:      1 / rank of the first chunk in any annotator's gold, over the whole saved ranking.
- evidence F1@k: F1 between the top-k chunks (the evidence passed to the generator) and an
  annotator's gold; best annotator wins, as in QASPER's official evidence F1.
- nDCG@k:   binary-relevance nDCG (as in BEIR/pytrec_eval for SciFact, whose qrels are all 1);
  best annotator wins. DCG = sum of 1/log2(rank + 1) over gold chunks in the top k, divided by
  the DCG of a perfect ranking of that annotator's gold.
Queries with no gold (meta["answerable"] == False) are skipped.

Latency is reported as the end-to-end total (sum of every stage the system ran) and per stage
(e.g. bm25, dense, rrf, rerank), so the cost of each step of the pipeline is visible.
"""
import numpy as np

from rag.schema import Query, Ranking


def latency_stats(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


def latency_breakdown(timings: list[dict[str, float]]) -> dict:
    """Mean/median/p95 of the total and of each stage, over per-query {stage: ms} dicts."""
    out = latency_stats([sum(t.values()) for t in timings])
    stages = list(dict.fromkeys(name for t in timings for name in t))
    out["by_stage"] = {name: latency_stats([t[name] for t in timings if name in t])
                       for name in stages}
    return out


def recall_at_k(ranked: list[str], gold: list[frozenset[str]], k: int) -> float:
    top = set(ranked[:k])
    return max(len(g & top) / len(g) for g in gold)


def evidence_f1(ranked: list[str], gold: list[frozenset[str]], k: int) -> float:
    top = set(ranked[:k])
    best = 0.0
    for g in gold:
        hit = len(g & top)
        if hit:
            precision, recall = hit / len(top), hit / len(g)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def ndcg_at_k(ranked: list[str], gold: list[frozenset[str]], k: int) -> float:
    best = 0.0
    for g in gold:
        dcg = sum(1.0 / np.log2(rank + 1) for rank, cid in enumerate(ranked[:k], start=1) if cid in g)
        ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(len(g), k) + 1))
        best = max(best, dcg / ideal)
    return best


def reciprocal_rank(ranked: list[str], gold: list[frozenset[str]]) -> float:
    any_gold = frozenset().union(*gold)
    for rank, cid in enumerate(ranked, start=1):
        if cid in any_gold:
            return 1.0 / rank
    return 0.0


def evaluate(
    rankings: list[Ranking], queries: list[Query], k_values: list[int],
    evidence_k: int | None = None, ndcg_k: int | None = None,
) -> dict:
    """Mean metrics over answerable queries. A query with no ranking counts as an empty ranking.

    Recall@k and MRR are always computed; evidence F1 only when evidence_k is given, and nDCG
    only when ndcg_k is given.
    """
    by_qid = {r.qid: r for r in rankings}
    scores: dict[str, list[float]] = {f"recall@{k}": [] for k in k_values}
    scores["mrr"] = []
    if evidence_k:
        scores[f"evidence_f1@{evidence_k}"] = []
    if ndcg_k:
        scores[f"ndcg@{ndcg_k}"] = []
    latencies, missing = [], 0

    for q in queries:
        if not q.gold:
            continue
        r = by_qid.get(q.qid)
        if r is None:
            missing += 1
        ranked = [cid for cid, _ in r.items] if r else []
        for k in k_values:
            scores[f"recall@{k}"].append(recall_at_k(ranked, q.gold, k))
        scores["mrr"].append(reciprocal_rank(ranked, q.gold))
        if evidence_k:
            scores[f"evidence_f1@{evidence_k}"].append(evidence_f1(ranked, q.gold, evidence_k))
        if ndcg_k:
            scores[f"ndcg@{ndcg_k}"].append(ndcg_at_k(ranked, q.gold, ndcg_k))
        if r and r.latency_ms:
            latencies.append(r.latency_ms)

    out = {name: float(np.mean(v)) for name, v in scores.items()}
    out["queries_evaluated"] = len(scores["mrr"])
    out["queries_missing_ranking"] = missing
    if latencies:
        out["latency_ms"] = latency_breakdown(latencies)
    return out
