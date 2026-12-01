"""CLI: token_lengths. How much chunk text the models cannot see because of their input limits.

all-MiniLM-L6-v2 (dense) truncates each chunk to 256 word pieces, and the ms-marco cross-encoder
truncates each (question, chunk) pair to 512. Writes counts and shares to
results/{dataset}/analysis/{split}_token_lengths.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.retrieval.dense import MODEL as DENSE_MODEL
from rag.retrieval.rerank import MODEL as RERANK_MODEL
from rag.utils.io import chunk_from_dict, query_from_dict, read_jsonl


def lengths(tokenizer, texts: list[str]) -> np.ndarray:
    """Word pieces per text, including the [CLS] and [SEP] tokens the model adds."""
    return np.array([len(ids) for ids in tokenizer(texts, add_special_tokens=True)["input_ids"]])


def main() -> None:
    ap = argparse.ArgumentParser(description="Share of chunks longer than the models' input limits.")
    ap.add_argument("--dataset", choices=["qasper", "scifact"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    data_dir = args.data_dir / args.dataset
    chunks = [chunk_from_dict(d) for d in read_jsonl(data_dir / f"{args.split}_chunks.jsonl")]
    queries = [query_from_dict(d) for d in read_jsonl(data_dir / f"{args.split}_queries.jsonl")]

    dense = SentenceTransformer(DENSE_MODEL)
    cross = CrossEncoder(RERANK_MODEL)
    chunk_len = lengths(dense.tokenizer, [c.text for c in chunks])
    # Both models use the same BERT uncased vocabulary; a pair costs query + chunk - 1 ([CLS] once).
    query_len = lengths(cross.tokenizer, [q.text for q in queries])

    out = {
        "dataset": args.dataset, "split": args.split, "chunks": len(chunks),
        "chunk_wordpieces": {
            "mean": float(chunk_len.mean()), "median": float(np.median(chunk_len)),
            "p95": float(np.percentile(chunk_len, 95)), "max": int(chunk_len.max()),
        },
        "dense_limit": dense.max_seq_length,
        "chunks_over_dense_limit": int((chunk_len > dense.max_seq_length).sum()),
        "share_over_dense_limit": float((chunk_len > dense.max_seq_length).mean()),
        # Share of the corpus's word pieces the dense model never reads.
        "share_of_text_cut_by_dense": float(
            np.clip(chunk_len - dense.max_seq_length, 0, None).sum() / chunk_len.sum()),
        "rerank_limit": cross.max_length,
        "chunks_over_rerank_limit_with_mean_query": int(
            (chunk_len + query_len.mean() - 1 > cross.max_length).sum()),
    }
    path = args.results_dir / args.dataset / "analysis" / f"{args.split}_token_lengths.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
