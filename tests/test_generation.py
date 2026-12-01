"""Prompt building, reply parsing and answer records, with a fake LLM (no server needed).

test_client_request_shape runs the real openai client against a tiny local HTTP server, to check
what is sent to vLLM.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag.generation.answer import answer_question
from rag.generation.checkpoint import read_checkpoint
from rag.generation.client import LLMClient
from rag.generation.parse import parse_response
from rag.generation.prompt import PROMPT_VERSION, build_prompt
from rag.schema import Chunk, Query, Ranking

CHUNKS = [
    Chunk("qasper:A:s0:p0", "A", "We train a transformer on the Europarl corpus.", "Experiments"),
    Chunk("qasper:A:s1:p0", "A", "BLEU improves by two points.", "Experiments ::: Results"),
    Chunk("qasper:A:f0", "A", "Table 1: BLEU scores.", "", "float"),
]
IDS = [c.chunk_id for c in CHUNKS]
BY_ID = {c.chunk_id: c for c in CHUNKS}


class FakeClient:
    model = "fake"

    def __init__(self, reply: str) -> None:
        self.reply, self.prompts = reply, []

    def complete(self, prompt: str):
        self.prompts.append(prompt)
        return self.reply, 12.5, {"prompt_tokens": 1, "completion_tokens": 1}


def test_prompt_labels_chunks_in_rank_order():
    prompt, cut = build_prompt("Which corpus?", CHUNKS)
    assert cut == 0
    positions = [prompt.index(f"[C{i}]") for i in (1, 2, 3)]
    assert positions == sorted(positions)
    assert "[C2] (section: Experiments ::: Results)" in prompt
    assert "[C3] (table or figure caption)" in prompt
    assert "Question: Which corpus?" in prompt


def test_prompt_truncates_long_chunks():
    long = Chunk("qasper:A:s2:p0", "A", " ".join(["word"] * 50), "Intro")
    prompt, cut = build_prompt("q", [long, CHUNKS[0]], max_chunk_words=10)
    assert cut == 1
    assert prompt.count("word") == 10


@pytest.mark.parametrize("reply", [
    '{"answer": "Europarl", "citations": ["C1"]}',
    '```json\n{"answer": "Europarl", "citations": ["C1"]}\n```',
    'Sure! {"answer": "Europarl", "citations": ["[C1]"]} Hope this helps.',
])
def test_parse_json_variants(reply):
    assert parse_response(reply, IDS) == ("Europarl", ["qasper:A:s0:p0"], True)


def test_parse_drops_unknown_and_duplicate_labels():
    reply = '{"answer": "two points", "citations": ["C2", "C9", "C2", "C3"]}'
    assert parse_response(reply, IDS)[1] == ["qasper:A:s1:p0", "qasper:A:f0"]


def test_parse_citations_as_numbers_or_a_string():
    assert parse_response('{"answer": "x", "citations": [2]}', IDS)[1] == ["qasper:A:s1:p0"]
    assert parse_response('{"answer": "x", "citations": "C3"}', IDS)[1] == ["qasper:A:f0"]


def test_parse_plain_text_falls_back_to_inline_labels():
    assert parse_response("Europarl [C1].", IDS) == ("Europarl.", ["qasper:A:s0:p0"], False)


def test_unanswerable_cites_nothing():
    reply = '{"answer": "Unanswerable.", "citations": ["C1"]}'
    assert parse_response(reply, IDS) == ("Unanswerable", [], True)


def test_answer_record_has_provenance_and_latency():
    q = Query("q1", "qasper", "Which corpus?", "A", [])
    r = Ranking("q1", "hybrid", [(cid, 1.0) for cid in reversed(IDS)], {"bm25": 1.0, "rerank": 2.0})
    client = FakeClient('{"answer": "Europarl", "citations": ["C3"]}')
    rec = answer_question(q, r, BY_ID, client, k=3)
    assert rec["retrieved"] == list(reversed(IDS))
    assert rec["cited"] == ["qasper:A:s0:p0"]  # C3 is the third chunk of the ranking
    assert rec["provenance"] == [{"chunk_id": "qasper:A:s0:p0", "doc_id": "A", "section": "Experiments",
                                  "kind": "paragraph", "text": CHUNKS[0].text}]
    assert rec["latency_ms"] == {"bm25": 1.0, "rerank": 2.0, "generate": 12.5}
    assert (rec["system"], rec["model"], rec["prompt_version"]) == ("hybrid", "fake", PROMPT_VERSION)


def test_answer_uses_only_top_k():
    q = Query("q1", "qasper", "Which corpus?", "A", [])
    r = Ranking("q1", "bm25", [(cid, 1.0) for cid in IDS])
    client = FakeClient('{"answer": "x", "citations": ["C3"]}')
    rec = answer_question(q, r, BY_ID, client, k=2)
    assert rec["retrieved"] == IDS[:2] and rec["cited"] == []
    assert "[C3]" not in client.prompts[0]


def test_context_budget_preserves_rank_order_and_shows_exact_excerpt():
    q = Query("q1", "qasper", "Which corpus?", "A", [])
    ranking = Ranking("q1", "bm25", [(cid, 1.0) for cid in IDS])
    client = FakeClient('{"answer": "Europarl", "citations": ["C1"]}')
    counts = iter([120, 80])
    client.count_tokens = lambda prompt: next(counts)
    record = answer_question(q, ranking, BY_ID, client, max_chunk_words=8, prompt_token_limit=100)
    assert record["preflight_prompt_tokens"] == 80
    assert [r["chunk_id"] for r in record["retrieved_evidence"]] == IDS
    assert record["retrieved_evidence"][0]["text"] == "We train a transformer ..."
    assert record["retrieved_evidence"][0]["text"] in client.prompts[0]
    assert record["provenance"][0]["text"] == CHUNKS[0].text


def test_checkpoint_recovers_partial_line_and_rejects_mixed_settings(tmp_path):
    path = tmp_path / "answers.jsonl"
    settings = {"model": "gemma", "system": "bm25", "prompt_version": "v1",
                "generation": {"temperature": 0}}
    saved = (json.dumps({"qid": "q1", **settings}) + "\n").encode()
    path.write_bytes(saved + b'{"qid": "q2')
    assert read_checkpoint(path, settings) == {"q1"}
    assert path.read_bytes() == saved
    with pytest.raises(ValueError, match="settings changed"):
        read_checkpoint(path, {**settings, "generation": {"temperature": 1}})


def test_client_request_shape():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LLMClient(f"http://127.0.0.1:{server.server_port}/v1", "m", max_tokens=7, seed=3)
        text, ms, usage = client.complete("hello")
    finally:
        server.shutdown()
    assert (text, usage) == ("hi", {"prompt_tokens": 3, "completion_tokens": 1}) and ms > 0
    body = seen["body"]
    assert seen["path"] == "/v1/chat/completions"
    assert body["model"] == "m" and body["messages"] == [{"role": "user", "content": "hello"}]
    assert (body["temperature"], body["max_tokens"], body["seed"]) == (0, 7, 3)


def test_parse_keeps_latex_backslashes_and_citations():
    reply = '```json\n{"answer": "$\\kappa = 0.7$ and \\"quoted\\" \\\\ ok", "citations": ["C2"]}\n```'
    answer, cited, parsed = parse_response(reply, IDS)
    assert answer == '$\\kappa = 0.7$ and "quoted" \\ ok'
    assert cited == ["qasper:A:s1:p0"]
    assert parsed
