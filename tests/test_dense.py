"""Dense retriever on a tiny two-paper corpus."""
import zlib
from dataclasses import replace

import numpy as np
import pytest

from rag.retrieval import dense
from rag.retrieval.dense import DenseRetriever
from rag.schema import Chunk, Query

CHUNKS = [
    Chunk("qasper:A:s0:p0", "A", "We train a transformer on the Europarl corpus.", "Intro"),
    Chunk("qasper:A:s1:p0", "A", "BLEU scores improve by two points over the baseline.", "Results"),
    Chunk("qasper:A:s1:p1", "A", "Ablations remove the pivot language.", "Results"),
    Chunk("qasper:B:s0:p0", "B", "We train a transformer on Europarl and report BLEU scores.", "Intro"),
]


class FakeModel:
    """Hashed bag of words: more shared words means higher cosine. Counts texts it encodes."""
    encoded = 0

    def __init__(self, name: str) -> None:
        pass

    def encode(self, texts, normalize_embeddings=False, **_):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().replace(".", " ").split():
                out[row, zlib.crc32(word.encode()) % 256] += 1
        FakeModel.encoded += len(texts)
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out


@pytest.fixture
def fake(monkeypatch):
    FakeModel.encoded = 0
    monkeypatch.setattr(dense, "SentenceTransformer", FakeModel)


def q(text: str, paper: str | None = "A") -> Query:
    return Query("q", "qasper", text, paper, [])


def built(chunks: list[Chunk] = CHUNKS, cache_dir=None) -> DenseRetriever:
    r = DenseRetriever(cache_dir=cache_dir)
    r.build(chunks)
    return r


def test_exact_chunk_text_ranks_itself_first(fake):
    r = built()
    for c in CHUNKS:
        top_id, top_score = r.retrieve(q(c.text, c.doc_id), 10).items[0]
        assert top_id == c.chunk_id
        assert top_score == pytest.approx(1.0)


def test_scoped_to_own_paper(fake):
    ids = [cid for cid, _ in built().retrieve(q("transformer Europarl BLEU scores"), 10).items]
    assert len(ids) == 3 and all(cid.startswith("qasper:A:") for cid in ids)


def test_unscoped_searches_every_chunk(fake):
    ids = [cid for cid, _ in built().retrieve(q("transformer Europarl BLEU scores", None), 10).items]
    assert len(ids) == len(CHUNKS)
    assert ids[0] == "qasper:B:s0:p0"  


def test_sorted_unique_and_at_most_k(fake):
    r = built()
    for k in (1, 2, 10):
        items = r.retrieve(q("BLEU baseline pivot"), k).items
        scores = [s for _, s in items]
        assert len(items) == min(k, 3)
        assert scores == sorted(scores, reverse=True)
        assert len({cid for cid, _ in items}) == len(items)


def test_records_latency(fake):
    assert "dense" in built().retrieve(q("BLEU"), 5).latency_ms


def test_cache_reused_when_chunks_unchanged(fake, tmp_path):
    first = built(cache_dir=tmp_path)
    assert FakeModel.encoded == len(CHUNKS)
    second = built(cache_dir=tmp_path)
    assert FakeModel.encoded == len(CHUNKS) 
    query = q("BLEU baseline")
    assert second.retrieve(query, 10).items == first.retrieve(query, 10).items


def test_cache_rebuilt_when_text_changes(fake, tmp_path):
    built(cache_dir=tmp_path)
    edited = [replace(CHUNKS[0], text="Something else entirely."), *CHUNKS[1:]]
    r = built(edited, cache_dir=tmp_path)
    assert FakeModel.encoded == 2 * len(CHUNKS)
    assert r.retrieve(q("Something else entirely."), 1).items[0][0] == "qasper:A:s0:p0"


def test_real_model_ranks_paraphrase_first():
    try:
        r = built()
    except OSError as e:  # model not downloaded and no network
        pytest.skip(f"{dense.MODEL} unavailable: {e}")
    top = r.retrieve(q("Which dataset was the model trained on?"), 3).items[0][0]
    assert top == "qasper:A:s0:p0"
