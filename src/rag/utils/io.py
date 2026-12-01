"""JSONL (de)serialization for the shared schema types."""
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from rag.schema import Chunk, Query, Ranking


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def chunk_to_dict(c: Chunk) -> dict:
    return asdict(c)


def chunk_from_dict(d: dict) -> Chunk:
    return Chunk(**d)


def query_to_dict(q: Query) -> dict:
    d = asdict(q)
    d["gold"] = [sorted(g) for g in q.gold]  # frozenset is not JSON-serializable
    return d


def query_from_dict(d: dict) -> Query:
    return Query(**{**d, "gold": [frozenset(g) for g in d["gold"]]})


def ranking_to_dict(r: Ranking) -> dict:
    return asdict(r)  # items become [chunk_id, score] lists


def ranking_from_dict(d: dict) -> Ranking:
    return Ranking(**{**d, "items": [(cid, score) for cid, score in d["items"]]})
