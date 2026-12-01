"""CLI: evaluate. Score saved rankings against gold and write a metrics file to results/."""
import argparse
import json
from pathlib import Path

from rag.eval.metrics import evaluate
from rag.utils.io import query_from_dict, ranking_from_dict, read_jsonl

# Metrics reported per dataset, as in the proposal. Recall@K and MRR are shared.
# QASPER adds its official evidence F1 over the top 5 chunks (the evidence passed to the generator).
# SciFact adds nDCG@10 (BEIR's main metric) and Recall@100, the share of relevant abstracts in the
# saved top 100, which bounds what fusion and reranking can recover.
METRICS = {
    "qasper": {"k_values": [1, 5, 10], "evidence_k": 5},
    "scifact": {"k_values": [1, 5, 10, 100], "ndcg_k": 10},
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Score saved rankings with the metrics for their dataset.")
    ap.add_argument("--dataset", choices=METRICS, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    data_dir = args.data_dir / args.dataset
    queries = [query_from_dict(d) for d in read_jsonl(data_dir / f"{args.split}_queries.jsonl")]
    run = args.runs_dir / args.dataset / args.system / f"{args.split}_ranking.jsonl"
    rankings = [ranking_from_dict(d) for d in read_jsonl(run)]

    metrics = {
        "dataset": args.dataset, "system": args.system, "split": args.split,
        **evaluate(rankings, queries, **METRICS[args.dataset]),
    }
    out = args.results_dir / args.dataset / args.system / f"{args.split}_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
