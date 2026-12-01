"""CLI: generate. Answer QASPER questions from a saved ranking's top-k chunks with the LLM.

Answers are appended to runs/qasper/{system}/{split}_answers_{prompt_version}.jsonl as soon as each
one arrives, so a job that ends early resumes where it stopped: questions already in the file are
skipped. Requests run in parallel (--workers) so vLLM can batch them.
"""
import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from pathlib import Path

import yaml

from rag.data.sample import read_qids
from rag.generation.answer import answer_question
from rag.generation.checkpoint import read_checkpoint
from rag.generation.client import LLMClient
from rag.generation.prompt import PROMPT_VERSION
from rag.utils.io import chunk_from_dict, query_from_dict, ranking_from_dict, read_jsonl


def append_row(file, row: dict) -> None:
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()


def log_failure(path: Path, info: dict, error: Exception, qid: str | None = None) -> None:
    with path.open("a", encoding="utf-8") as file:
        append_row(file, {
            **info, "qid": qid, "time_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__, "status_code": getattr(error, "status_code", None),
            "error": str(error)[:2000],
        })


def generate_pending(queries, worker, workers, output, failures, info) -> None:
    """Checkpoint successes, including in-flight requests after a failure, before exiting."""
    remaining = iter(queries)
    failed = False
    start = time.perf_counter()
    with output.open("a", encoding="utf-8") as file, ThreadPoolExecutor(workers) as pool:
        pending = {pool.submit(worker, q): q.qid for q in islice(remaining, workers)}
        completed = 0
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                qid = pending.pop(future)
                try:
                    row = future.result()
                except Exception as error:
                    log_failure(failures, info, error, qid)
                    print(f"  Failed {qid}: {type(error).__name__}")
                    failed = True
                    continue
                append_row(file, {**row, "generation": info["generation"]})
                completed += 1
                if completed % 25 == 0 or completed == len(queries):
                    print(f"  {completed}/{len(queries)} in {time.perf_counter() - start:.0f}s")
            if not failed:
                for q in islice(remaining, len(finished)):
                    pending[pool.submit(worker, q)] = q.qid
    if failed:
        raise SystemExit(
            f"See {failures}. Check the tunnel and server, then rerun to resume from {output}."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate answers with provenance from a saved ranking.")
    ap.add_argument("--system", required=True, help="retrieval system whose ranking is used")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--qids-file", type=Path, help="answer only these questions (e.g. the test sample)")
    ap.add_argument("--limit", type=int, help="answer at most this many questions (for a quick check)")
    ap.add_argument("--config", type=Path, default=Path("configs/generation.yaml"))
    ap.add_argument("--model", help="default: model in --config")
    ap.add_argument("--base-url", help="default: $VLLM_BASE_URL, else base_url in --config")
    ap.add_argument("--workers", type=int, choices=range(1, 5), help="default: workers in --config")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/qasper"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/qasper"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    workers = args.workers or cfg.get("workers", 4)
    if not 1 <= workers <= 4:
        ap.error("workers must be between 1 and 4")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    client = LLMClient(
        base_url=args.base_url or os.environ.get("VLLM_BASE_URL") or cfg["base_url"],
        model=args.model or cfg["model"], temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"], seed=cfg["seed"],
        timeout=cfg.get("timeout_seconds", 60), retries=cfg.get("retries", 2),
    )

    chunk_file = args.data_dir / f"{args.split}_chunks.jsonl"
    query_file = args.data_dir / f"{args.split}_queries.jsonl"
    run_dir = args.runs_dir / args.system
    ranking_file = run_dir / f"{args.split}_ranking.jsonl"
    chunks = {c.chunk_id: c for c in map(chunk_from_dict, read_jsonl(chunk_file))}
    queries = [query_from_dict(d) for d in read_jsonl(query_file)]
    if args.qids_file:
        ids = read_qids(args.qids_file)
        wanted = set(ids)
        unknown = wanted - {q.qid for q in queries}
        if not ids or len(wanted) != len(ids) or unknown:
            ap.error(f"expected nonempty, unique question IDs for {args.split}; {len(unknown)} unknown")
        queries = [q for q in queries if q.qid in wanted]
    rankings = {r.qid: r for r in map(ranking_from_dict, read_jsonl(ranking_file))}

    out = run_dir / f"{args.split}_answers_{PROMPT_VERSION}.jsonl"
    failures = run_dir / f"{args.split}_failures_{PROMPT_VERSION}.jsonl"
    context = cfg.get("context_window")
    info = {
        "model": client.model, "system": args.system, "prompt_version": PROMPT_VERSION,
        "generation": {
            **{key: cfg[key] for key in ("temperature", "seed", "max_tokens", "top_k", "max_chunk_words")},
            "context_window": context, "workers": workers,
            "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                             for p in (chunk_file, query_file, ranking_file)},
        },
    }
    try:
        done = read_checkpoint(out, info)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    todo = [q for q in queries if q.qid not in done][: args.limit]
    ready = sum(q.qid in done for q in queries)
    print(f"{args.system} {args.split}: {ready} answered already, {len(todo)} to go "
          f"({client.model} at {client.base_url})")
    if not todo:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        advertised = client.check_model()
        if context is not None and advertised is not None and context > advertised:
            raise ValueError(f"Configured context {context} exceeds server limit {advertised}")
        budget = None if context is None else context - client.max_tokens
        if budget is not None and budget <= 0:
            raise ValueError("Context must leave room for both the prompt and completion")
    except Exception as error:
        log_failure(failures, info, error)
        raise SystemExit(
            f"Gemma preflight failed at {client.base_url}: {error}. "
            f"Check the SSH tunnel and /v1/models. Details: {failures}"
        ) from None

    def worker(q):
        return answer_question(
            q, rankings[q.qid], chunks, client, cfg["top_k"], cfg["max_chunk_words"], budget,
        )

    generate_pending(todo, worker, workers, out, failures, info)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
