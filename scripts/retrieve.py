"""CLI: retrieve. Run every query of a split through a retriever and save the rankings."""
import argparse
import time
from pathlib import Path

from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.dense_maxp import DenseMaxPRetriever
from rag.utils.io import (
    chunk_from_dict, query_from_dict, ranking_to_dict, read_jsonl, write_jsonl,
)

# dense_maxp is an ablation: dense scored by its best passage (see rag/retrieval/dense_maxp.py).
SYSTEMS = {"bm25": BM25Retriever, "dense": DenseRetriever, "dense_maxp": DenseMaxPRetriever}
# QASPER questions search only their own paper; SciFact claims search the whole corpus.
SCOPED = {"qasper": True, "scifact": False}


def make_retriever(system: str, dataset: str):
    if system == "bm25":
        return BM25Retriever(scoped=SCOPED[dataset])
    return SYSTEMS[system]()  # dense and dense_maxp take their scope from each query's scope_doc_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieve top-k chunks for every query and save rankings.")
    ap.add_argument("--dataset", choices=SCOPED, required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    # Deeper than the k=10 we evaluate, so fusion and reranking can reuse these runs.
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    data_dir = args.data_dir / args.dataset
    chunks = [chunk_from_dict(d) for d in read_jsonl(data_dir / f"{args.split}_chunks.jsonl")]
    queries = [query_from_dict(d) for d in read_jsonl(data_dir / f"{args.split}_queries.jsonl")]

    retriever = make_retriever(args.system, args.dataset)
    start = time.perf_counter()
    retriever.build(chunks)
    build_s = time.perf_counter() - start

    rankings = [retriever.retrieve(q, args.k) for q in queries]
    out = args.runs_dir / args.dataset / args.system / f"{args.split}_ranking.jsonl"
    write_jsonl(out, map(ranking_to_dict, rankings))
    print(f"{args.dataset} {args.system} {args.split}: {len(chunks)} chunks indexed in {build_s:.1f}s, "
          f"{len(rankings)} queries -> {out}")


if __name__ == "__main__":
    main()
