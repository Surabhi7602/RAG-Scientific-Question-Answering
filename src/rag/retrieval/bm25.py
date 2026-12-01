"""BM25 baseline (bm25s). One index per document when scoped (QASPER), one global index otherwise."""
import time
from collections import defaultdict

import bm25s
import numpy as np
import Stemmer

from rag.schema import Chunk, Query, Ranking


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, scoped: bool = True) -> None:
        self.k1, self.b, self.scoped = k1, b, scoped
        self._stemmer = Stemmer.Stemmer("english")
        # key -> (index, chunk_ids); key is the doc_id when scoped, else None
        self._indexes: dict[str | None, tuple[bm25s.BM25, list[str]]] = {}

    def _tokenize(self, texts: str | list[str], return_ids: bool = True):
        return bm25s.tokenize(
            texts, stopwords="en", stemmer=self._stemmer, return_ids=return_ids, show_progress=False,
        )

    def build(self, chunks: list[Chunk]) -> None:
        groups: dict[str | None, list[Chunk]] = defaultdict(list)
        for c in chunks:
            groups[c.doc_id if self.scoped else None].append(c)
        self._indexes = {}
        for key, group in groups.items():
            index = bm25s.BM25(k1=self.k1, b=self.b)
            index.index(self._tokenize([c.text for c in group]), show_progress=False)
            self._indexes[key] = (index, [c.chunk_id for c in group])

    def retrieve(self, query: Query, k: int) -> Ranking:
        start = time.perf_counter()
        index, chunk_ids = self._indexes[query.scope_doc_id if self.scoped else None]
        tokens = self._tokenize(query.text, return_ids=False)[0]
        items: list[tuple[str, float]] = []
        if tokens:  # a query made only of stopwords has nothing to match
            # Score every chunk and sort with numpy, as dense.py does. bm25s's own top-k uses JAX
            # when installed, which recompiles for each new index size (~17 ms on a paper's first
            # query); a stable sort also keeps tied scores in chunk order.
            scores = index.get_scores(tokens)
            top = np.argsort(-scores, kind="stable")[:k]
            items = [(chunk_ids[i], float(scores[i])) for i in top]
        ms = (time.perf_counter() - start) * 1000
        return Ranking(query.qid, self.name, items, {"bm25": ms})
