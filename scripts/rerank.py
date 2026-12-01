"""CLI: rerank. Rescore the top N of a saved ranking with the cross-encoder and save the result."""
import argparse
import time
from pathlib import Path

from rag.retrieval.rerank import CrossEncoderReranker
from rag.schema import Ranking
from rag.utils.io import (
    chunk_from_dict, query_from_dict, ranking_from_dict, ranking_to_dict, read_jsonl, write_jsonl,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Rerank the top N of a saved ranking with a cross-encoder.")
    ap.add_argument("--dataset", choices=["qasper", "scifact"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--input", default="rrf", help="system whose ranking is reranked")
    ap.add_argument("--name", default="hybrid", help="system name for the reranked run")
    ap.add_argument("--top-n", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    data_dir = args.data_dir / args.dataset
    texts = {c.chunk_id: c.text for c in map(chunk_from_dict, read_jsonl(data_dir / f"{args.split}_chunks.jsonl"))}
    queries = {q.qid: q for q in map(query_from_dict, read_jsonl(data_dir / f"{args.split}_queries.jsonl"))}
    path = args.runs_dir / args.dataset / args.input / f"{args.split}_ranking.jsonl"
    fused = [ranking_from_dict(d) for d in read_jsonl(path)]

    reranker = CrossEncoderReranker(batch_size=args.batch_size)
    start = time.perf_counter()
    reranked = [reranker.rerank(queries[r.qid], r, texts, args.top_n, system=args.name) for r in fused]
    out = args.runs_dir / args.dataset / args.name / f"{args.split}_ranking.jsonl"
    write_jsonl(out, map(ranking_to_dict, reranked))
    print(f"{args.dataset} {args.name} {args.split}: reranked top {args.top_n} of {args.input} "
          f"for {len(reranked)} queries in {time.perf_counter() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
