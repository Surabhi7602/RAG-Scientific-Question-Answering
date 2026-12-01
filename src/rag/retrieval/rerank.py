"""Cross-encoder reranking (Nogueira and Cho, 2019).

A cross-encoder reads the question and a chunk together and scores their relevance. It is too slow
to run on every chunk, so it rescores only the top N of a first-stage ranking (here, the RRF fusion);
chunks below N keep their first-stage order after the reranked ones.
"""
import time

from sentence_transformers import CrossEncoder

from rag.schema import Query, Ranking

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = MODEL, batch_size: int = 64) -> None:
        self.model_name, self.batch_size = model_name, batch_size
        self._model = CrossEncoder(model_name)

    def rerank(self, query: Query, ranking: Ranking, texts: dict[str, str], top_n: int,
               system: str = "hybrid") -> Ranking:
        """Rescore the top_n items of ranking; texts maps chunk_id to chunk text."""
        start = time.perf_counter()
        head = [cid for cid, _ in ranking.items[:top_n]]
        tail = [cid for cid, _ in ranking.items[top_n:]]
        items: list[tuple[str, float]] = []
        if head:
            scores = self._model.predict([(query.text, texts[cid]) for cid in head],
                                         batch_size=self.batch_size, show_progress_bar=False)
            # stable sort: equal scores keep their fused order
            items = sorted(zip(head, map(float, scores)), key=lambda item: -item[1])
        # Chunks below top_n keep their fused order. Their scores are placeholders below every
        # reranked score, so the list stays sorted; only the order is meaningful.
        floor = items[-1][1] if items else 0.0
        items += [(cid, floor - 1 - i) for i, cid in enumerate(tail)]
        latency = dict(ranking.latency_ms)
        latency["rerank"] = (time.perf_counter() - start) * 1000
        return Ranking(ranking.qid, system, items, latency)
