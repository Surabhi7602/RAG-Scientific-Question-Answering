"""CLI: check_beir_metrics. Cross-check our metrics against BEIR's evaluator (pytrec_eval).

Scores a saved ranking with both rag.eval.metrics and beir's EvaluateRetrieval and prints them side
by side. Meant for datasets with one gold set per query (SciFact); QASPER's best-annotator rule has
no BEIR equivalent. Rankings are passed to BEIR as 1/rank scores so pytrec_eval sees exactly our
order (it would otherwise break score ties by doc id).
"""
import argparse
from pathlib import Path

from beir.retrieval.evaluation import EvaluateRetrieval

from rag.eval.metrics import evaluate
from rag.utils.io import query_from_dict, ranking_from_dict, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare our metrics with BEIR's on a saved ranking.")
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    queries = [query_from_dict(d) for d in read_jsonl(args.data_dir / args.dataset / f"{args.split}_queries.jsonl")]
    if any(len(q.gold) > 1 for q in queries):
        raise SystemExit("queries have several annotators; BEIR has no best-annotator equivalent")
    rankings = [ranking_from_dict(d) for d in read_jsonl(args.runs_dir / args.dataset / args.system / f"{args.split}_ranking.jsonl")]

    qrels = {q.qid: {cid: 1 for cid in q.gold[0]} for q in queries if q.gold}
    results = {r.qid: {cid: 1.0 / rank for rank, (cid, _) in enumerate(r.items, start=1)}
               for r in rankings if r.qid in qrels}
    k_values = [1, 5, 10, 100]
    ndcg, _map, recall, _p = EvaluateRetrieval.evaluate(qrels, results, k_values)
    mrr = EvaluateRetrieval.evaluate_custom(qrels, results, [100], metric="mrr")

    ours = evaluate(rankings, queries, k_values, ndcg_k=10)
    rows = [("ndcg@10", ours["ndcg@10"], ndcg["NDCG@10"]), ("mrr", ours["mrr"], mrr["MRR@100"])]
    rows += [(f"recall@{k}", ours[f"recall@{k}"], recall[f"Recall@{k}"]) for k in k_values]
    print(f"{args.dataset} {args.system} {args.split} ({len(qrels)} queries)")
    print(f"{'metric':<11}{'ours':>9}{'beir':>9}{'diff':>10}")
    worst = 0.0
    for name, a, b in rows:
        worst = max(worst, abs(a - b))
        print(f"{name:<11}{a:>9.4f}{b:>9.4f}{a - b:>+10.5f}")
    # BEIR rounds to 5 decimals
    print("MATCH" if worst <= 1e-4 else "MISMATCH")


if __name__ == "__main__":
    main()
