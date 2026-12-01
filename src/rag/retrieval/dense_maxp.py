"""Dense retrieval with MaxP passage scoring (Dai and Callan, 2019). An ablation, not a baseline.

all-MiniLM-L6-v2 reads at most 256 word pieces, so the dense baseline never sees the end of a long
chunk (71% of SciFact abstracts are cut, losing 29% of their text; 3.9% of QASPER chunks). Here each
chunk is split into passages that fit the model, on sentence boundaries with a one-sentence overlap,
each passage is embedded, and a chunk scores as its best passage. Chunks, gold and the returned
ranking are unchanged (one entry per chunk), so the evaluation is identical to the dense baseline.
"""
import re
import time
from collections.abc import Callable

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.retrieval.dense import DenseRetriever
from rag.schema import Chunk, Query, Ranking

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? when the next sentence starts with a capital, digit or bracket.

    Simple on purpose: a wrong split (e.g. after "et al. Smith") only moves a passage boundary.
    """
    return [s for s in _SENTENCE_END.split(text.strip()) if s]


def split_passages(text: str, budget: int, count: Callable[[list[str]], list[int]]) -> list[str]:
    """Pack whole sentences greedily into passages of at most budget tokens.

    Each passage after the first starts with the previous passage's last sentence, so a fact
    stated across a boundary is seen whole at least once. A single sentence longer than budget
    becomes its own passage and is truncated by the model, as in the baseline. Text that already
    fits is returned as one passage, identical to the baseline's input.
    """
    sentences = split_sentences(text)
    if not sentences:
        return [text]
    lengths = count(sentences)
    if sum(lengths) <= budget:
        return [text]
    passages: list[list[int]] = [[]]
    used = 0
    for i, n in enumerate(lengths):
        if passages[-1] and used + n > budget:
            prev = passages[-1][-1]
            # carry the last sentence over unless that alone would overflow the new passage
            passages.append([prev] if lengths[prev] + n <= budget else [])
            used = sum(lengths[j] for j in passages[-1])
        passages[-1].append(i)
        used += n
    return [" ".join(sentences[j] for j in p) for p in passages]


class DenseMaxPRetriever(DenseRetriever):
    name = "dense_maxp"

    def build(self, chunks: list[Chunk]) -> None:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        budget = self._model.max_seq_length - 2  # [CLS] and [SEP]
        tok = self._model.tokenizer

        def count(texts: list[str]) -> list[int]:
            return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]

        passages: list[Chunk] = []
        parent: list[int] = []
        for i, c in enumerate(chunks):
            for j, text in enumerate(split_passages(c.text, budget, count)):
                # same doc_id as the chunk, so scoped (QASPER) queries still see only their paper
                passages.append(Chunk(f"{c.chunk_id}#p{j}", c.doc_id, text, c.section_path, c.kind))
                parent.append(i)
        self.chunk_ids = [c.chunk_id for c in chunks]
        self._parent = np.array(parent)
        self.passages_per_chunk = len(passages) / max(len(chunks), 1)
        super().build(passages)  # embeds (and caches) passages, and groups their rows by doc_id

    def retrieve(self, query: Query, k: int) -> Ranking:
        start = time.perf_counter()
        rows = self._rows[query.scope_doc_id]
        scores = self._emb[rows] @ self._encode([query.text])[0]
        parents = self._parent[rows]
        # MaxP: a chunk scores as its best passage
        best = np.full(len(self.chunk_ids), -np.inf, dtype=np.float32)
        np.maximum.at(best, parents, scores)
        cand = np.unique(parents)  # chunks in scope, in corpus order
        top = cand[np.argsort(-best[cand], kind="stable")[:k]]
        items = [(self.chunk_ids[i], float(best[i])) for i in top]
        ms = (time.perf_counter() - start) * 1000
        return Ranking(query.qid, self.name, items, {"dense_maxp": ms})
