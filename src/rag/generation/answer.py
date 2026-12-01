"""Answer a question from the top-ranked chunks and retain the evidence and timings."""
import time
from typing import Protocol

from rag.generation.parse import parse_response
from rag.generation.prompt import PROMPT_VERSION, build_prompt, excerpt_text, label
from rag.schema import Chunk, Query, Ranking


class Client(Protocol):
    model: str

    def complete(self, prompt: str) -> tuple[str, float, dict]: ...

    def count_tokens(self, prompt: str) -> int: ...


def _evidence(chunk: Chunk, text: str) -> dict:
    return {"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id, "section": chunk.section_path,
            "kind": chunk.kind, "text": text}

def answer_question(
    query: Query, ranking: Ranking, chunks: dict[str, Chunk], client: Client,
    k: int = 5, max_chunk_words: int = 400, prompt_token_limit: int | None = None,
) -> dict:
    top = [chunks[cid] for cid, _ in ranking.items[:k]]
    timing = dict(ranking.latency_ms)
    prompt_tokens = None
    prompt, truncated = build_prompt(query.text, top, max_chunk_words)
    if prompt_token_limit is not None:
        start = time.perf_counter()
        prompt_tokens = client.count_tokens(prompt)
        while prompt_tokens > prompt_token_limit:
            if max_chunk_words == 0:
                raise ValueError(f"Question and excerpt headers exceed the {prompt_token_limit}-token budget")
            max_chunk_words //= 2
            prompt, truncated = build_prompt(query.text, top, max_chunk_words)
            prompt_tokens = client.count_tokens(prompt)
        timing["prompt_budget"] = (time.perf_counter() - start) * 1000
    raw, ms, usage = client.complete(prompt)
    answer, cited, parsed = parse_response(raw, [c.chunk_id for c in top])
    return {
        "qid": query.qid,
        "system": ranking.system,
        "model": client.model,
        "prompt_version": PROMPT_VERSION,
        "answer": answer,
        "cited": cited,
        "provenance": [_evidence(chunks[cid], chunks[cid].text) for cid in cited],
        "retrieved": [c.chunk_id for c in top],
        "retrieved_evidence": [
            {"label": label(i), **_evidence(c, excerpt_text(c.text, max_chunk_words)[0])}
            for i, c in enumerate(top)
        ],
        "parsed_json": parsed,
        "raw": raw,
        "truncated_chunks": truncated,
        "preflight_prompt_tokens": prompt_tokens,
        "usage": usage,
        "latency_ms": {**timing, "generate": ms},
    }
