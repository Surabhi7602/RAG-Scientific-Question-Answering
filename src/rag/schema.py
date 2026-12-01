"""Shared data contracts. Change only by team agreement."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    chunk_id: str        # "qasper:{paper_id}:s{sec}:p{para}" | "qasper:{paper_id}:f{idx}" | "scifact:{doc_id}"
    doc_id: str
    text: str            # plain text, never enriched here
    section_path: str    # "Experiments ::: Results"; "" for SciFact
    kind: str = "paragraph"  # paragraph | float | abstract


@dataclass
class Query:
    qid: str
    dataset: str                     # "qasper" | "scifact"
    text: str
    scope_doc_id: str | None         # QASPER: own paper; SciFact: None
    gold: list[frozenset[str]]       # one set of chunk_ids per annotator
    meta: dict = field(default_factory=dict)


@dataclass
class Ranking:
    qid: str
    system: str
    items: list[tuple[str, float]]   # (chunk_id, score), best first
    latency_ms: dict[str, float] = field(default_factory=dict)
