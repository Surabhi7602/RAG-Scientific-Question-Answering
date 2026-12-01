"""Retriever interface. Fusion and reranking wrap other retrievers."""
from typing import Protocol

from rag.schema import Chunk, Query, Ranking


class Retriever(Protocol):
    name: str

    def build(self, chunks: list[Chunk]) -> None: ...

    def retrieve(self, query: Query, k: int) -> Ranking: ...
