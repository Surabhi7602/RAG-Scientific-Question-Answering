"""Reciprocal Rank Fusion (Cormack et al., 2009) over saved rankings.

Each chunk scores sum(1 / (k + rank)) over the rankings it appears in, so chunks that several
systems rank highly come first. Only ranks are used, because BM25 and dense scores are on
different scales.
"""
import time

from rag.schema import Ranking


def rrf(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked chunk-id lists, best first. Ties keep the order chunks were first seen."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def drop_zero_scores(ranking: Ranking) -> Ranking:
    """Remove items scored 0. BM25 gives 0 to chunks sharing no term with the question, and
    their relative order is arbitrary, so their ranks should not count in fusion."""
    return Ranking(ranking.qid, ranking.system, [(c, s) for c, s in ranking.items if s > 0],
                   ranking.latency_ms)


def fuse(rankings: list[Ranking], system: str = "rrf", k: int = 60, depth: int = 100) -> Ranking:
    """Fuse one question's rankings from several systems into one ranking of at most depth items.

    Latency is the sum of the input systems' latencies plus the fusion step.
    """
    qids = {r.qid for r in rankings}
    if len(qids) != 1:
        raise ValueError(f"rankings are for different questions: {sorted(qids)}")
    start = time.perf_counter()
    items = rrf([[cid for cid, _ in r.items] for r in rankings], k)[:depth]
    latency = {name: ms for r in rankings for name, ms in r.latency_ms.items()}
    latency[system] = (time.perf_counter() - start) * 1000
    return Ranking(qids.pop(), system, items, latency)
