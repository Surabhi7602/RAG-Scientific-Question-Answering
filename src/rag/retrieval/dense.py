"""Dense baseline (all-MiniLM-L6-v2). Embeddings are cached on disk; scoped queries search only their own document."""
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.schema import Chunk, Query, Ranking

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever:
    name = "dense"

    def __init__(
        self, model_name: str = MODEL, cache_dir: Path | None = Path("indexes/dense"),
        batch_size: int = 64,
    ) -> None:
        self.model_name, self.cache_dir, self.batch_size = model_name, cache_dir, batch_size
        self._model: SentenceTransformer | None = None
        self._emb = np.empty((0, 0), dtype=np.float32)
        self._chunk_ids: list[str] = []
        self._rows: dict[str | None, np.ndarray] = {}

    def _encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        emb = self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=progress,
        )
        return np.asarray(emb, dtype=np.float32)

    def _cache_for(self, chunks: list[Chunk]) -> Path | None:
        """Cache folder keyed by model and every (chunk_id, text), so any change re-embeds."""
        if self.cache_dir is None:
            return None
        h = hashlib.sha256(self.model_name.encode())
        for c in chunks:
            h.update(f"\0{c.chunk_id}\0{c.text}".encode())
        return self.cache_dir / self.model_name.split("/")[-1] / h.hexdigest()[:16]

    def _load_or_encode(self, chunks: list[Chunk]) -> np.ndarray:
        cache = self._cache_for(chunks)
        if (
            cache and (cache / "embeddings.npy").exists()
            and json.loads((cache / "chunk_ids.json").read_text()) == self._chunk_ids
        ):
            return np.load(cache / "embeddings.npy")
        emb = self._encode([c.text for c in chunks], progress=True)
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "chunk_ids.json").write_text(json.dumps(self._chunk_ids))
            np.save(cache / "embeddings.npy", emb)
        return emb

    def build(self, chunks: list[Chunk]) -> None:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._emb = self._load_or_encode(chunks)
        groups: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            groups[c.doc_id].append(i)
        self._rows = {doc_id: np.array(rows) for doc_id, rows in groups.items()}
        self._rows[None] = np.arange(len(chunks))

    def retrieve(self, query: Query, k: int) -> Ranking:
        start = time.perf_counter()
        rows = self._rows[query.scope_doc_id]
        scores = self._emb[rows] @ self._encode([query.text])[0]
        top = np.argsort(-scores, kind="stable")[:k]
        items = [(self._chunk_ids[rows[i]], float(scores[i])) for i in top]
        ms = (time.perf_counter() - start) * 1000
        return Ranking(query.qid, self.name, items, {"dense": ms})
