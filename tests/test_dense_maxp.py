"""MaxP dense retrieval: passage splitting and best-passage scoring (fake model, no download)."""
import numpy as np
import pytest

from rag.retrieval import dense, dense_maxp
from rag.retrieval.dense_maxp import DenseMaxPRetriever, split_passages, split_sentences
from rag.schema import Chunk, Query
from test_dense import FakeModel


def words(texts):
    return [len(t.split()) for t in texts]


class FakeTokenizer:
    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


class FakeMaxPModel(FakeModel):
    max_seq_length = 8  # passage budget 6 words
    tokenizer = FakeTokenizer()


@pytest.fixture
def fake(monkeypatch):
    FakeModel.encoded = 0
    monkeypatch.setattr(dense, "SentenceTransformer", FakeMaxPModel)
    monkeypatch.setattr(dense_maxp, "SentenceTransformer", FakeMaxPModel)


def test_split_sentences():
    assert split_sentences("A b. C d? 3 e! (f) g. h i") == ["A b.", "C d?", "3 e!", "(f) g. h i"]


def test_short_text_is_one_unchanged_passage():
    text = "Short title. Short body."
    assert split_passages(text, 10, words) == [text]


def test_passages_fit_budget_and_overlap_by_one_sentence():
    text = "One two three. Four five. Six seven eight. Nine ten."
    assert split_passages(text, 6, words) == [
        "One two three. Four five.", "Four five. Six seven eight.", "Six seven eight. Nine ten.",
    ]


def test_no_overlap_when_carried_sentence_would_overflow():
    text = "A b c d. E f g h. I j."
    # budget 5: each 4-word sentence plus its predecessor overflows, so no passage carries one over
    assert split_passages(text, 5, words) == ["A b c d.", "E f g h.", "I j."]


def test_overlong_sentence_is_its_own_passage():
    text = "A b. C d e f g h i. J k."
    assert split_passages(text, 3, words) == ["A b.", "C d e f g h i.", "J k."]


CHUNKS = [
    # the matching words sit at the end of a long chunk, past one passage
    Chunk("s:1", "1", "Intro words here. More filler text. Vitamin bone density.", "", "abstract"),
    Chunk("s:2", "2", "Vitamin overview. Unrelated stuff.", "", "abstract"),
    Chunk("s:3", "3", "Nothing relevant at all.", "", "abstract"),
]


def test_chunk_scores_as_its_best_passage(fake):
    r = DenseMaxPRetriever(cache_dir=None)
    r.build(CHUNKS)
    assert r.passages_per_chunk > 1
    ranking = r.retrieve(Query("q", "scifact", "vitamin bone density", None, []), k=10)
    ids = [cid for cid, _ in ranking.items]
    assert ids[0] == "s:1"                       # found via its last passage
    assert sorted(ids) == ["s:1", "s:2", "s:3"]  # one entry per chunk, no passage ids
    scores = [s for _, s in ranking.items]
    assert scores == sorted(scores, reverse=True)
    assert "dense_maxp" in ranking.latency_ms


def test_scoped_query_sees_only_its_document(fake):
    chunks = [Chunk("a:1", "A", "Vitamin bone density.", ""), Chunk("b:1", "B", "Vitamin bone.", "")]
    r = DenseMaxPRetriever(cache_dir=None)
    r.build(chunks)
    ranking = r.retrieve(Query("q", "qasper", "vitamin bone", "B", []), k=10)
    assert [cid for cid, _ in ranking.items] == ["b:1"]
    assert np.isfinite(ranking.items[0][1])
