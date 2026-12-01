"""CLI: significance. Paired bootstrap test between systems on one per-query metric.

For each pair (A, B), resample the evaluated queries with replacement many times and record the
mean difference A - B. Reports the observed difference, a 95% confidence interval, and a
two-sided p-value (twice the share of resamples on the other side of zero). Pairs are scored on the
same queries, so per-question difficulty cancels out.

Retrieval metrics are read from saved rankings over every answerable question. The QASPER answer
metrics (answer_f1, answer_evidence_f1) are read from the generated answers, scored per question
with the official script, over the questions in --qids-file (the 300-question test sample).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from rag.data import qasper
from rag.data.sample import read_qids
from rag.eval import qasper_official
from rag.eval.answers import answer_f1_per_question, evidence_f1_per_question
from rag.eval.metrics import evidence_f1, ndcg_at_k, recall_at_k, reciprocal_rank
from rag.generation.prompt import PROMPT_VERSION
from rag.utils.io import query_from_dict, ranking_from_dict, read_jsonl

METRICS = {
    "ndcg@10": lambda ranked, gold: ndcg_at_k(ranked, gold, 10),
    "recall@5": lambda ranked, gold: recall_at_k(ranked, gold, 5),
    "recall@10": lambda ranked, gold: recall_at_k(ranked, gold, 10),
    "mrr": reciprocal_rank,
    "evidence_f1@5": lambda ranked, gold: evidence_f1(ranked, gold, 5),
}
ANSWER_METRICS = {"answer_f1": answer_f1_per_question, "answer_evidence_f1": evidence_f1_per_question}
# Answers were generated for the baselines and the full proposed system only.
DEFAULT_SYSTEMS = {"retrieval": ["bm25", "dense", "rrf", "hybrid"], "answers": ["bm25", "dense", "hybrid"]}


def per_query(run: Path, queries: list, metric: str) -> np.ndarray:
    by_qid = {r.qid: [cid for cid, _ in r.items] for r in map(ranking_from_dict, read_jsonl(run))}
    return np.array([METRICS[metric](by_qid.get(q.qid, []), q.gold) for q in queries])


def answer_scores(args) -> tuple[int, dict[str, np.ndarray]]:
    if args.dataset != "qasper" or not args.qids_file:
        raise SystemExit("answer metrics need --dataset qasper and --qids-file")
    qids = read_qids(args.qids_file)
    gold_all = qasper_official.get_answers_and_evidence(qasper.load_papers(args.split), False)
    gold = {qid: gold_all[qid] for qid in qids}
    scores = {}
    for s in args.systems:
        path = args.runs_dir / "qasper" / s / f"{args.split}_answers_{args.prompt_version}.jsonl"
        per_q = ANSWER_METRICS[args.metric](list(read_jsonl(path)), gold)
        scores[s] = np.array([per_q[qid] for qid in qids])
    return len(qids), scores


def retrieval_scores(args) -> tuple[int, dict[str, np.ndarray]]:
    queries = [q for q in map(query_from_dict, read_jsonl(
        args.data_dir / args.dataset / f"{args.split}_queries.jsonl")) if q.gold]
    return len(queries), {s: per_query(args.runs_dir / args.dataset / s / f"{args.split}_ranking.jsonl",
                                       queries, args.metric) for s in args.systems}


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired bootstrap significance between systems.")
    ap.add_argument("--dataset", choices=["qasper", "scifact"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--systems", nargs="+",
                    help="default: bm25 dense rrf hybrid (retrieval), bm25 dense hybrid (answers)")
    ap.add_argument("--metric", choices=[*METRICS, *ANSWER_METRICS], required=True)
    ap.add_argument("--qids-file", type=Path, help="questions to compare (answer metrics only)")
    ap.add_argument("--prompt-version", default=PROMPT_VERSION)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    is_answer = args.metric in ANSWER_METRICS
    args.systems = args.systems or DEFAULT_SYSTEMS["answers" if is_answer else "retrieval"]
    n, scores = answer_scores(args) if is_answer else retrieval_scores(args)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.resamples, n))

    rows = []
    for a, b in itertools.combinations(args.systems, 2):
        diff = scores[a] - scores[b]
        boot = diff[idx].mean(axis=1)
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"a": a, "b": b, "mean_a": float(scores[a].mean()), "mean_b": float(scores[b].mean()),
                     "diff": float(diff.mean()), "ci95": [float(lo), float(hi)], "p": float(p)})

    print(f"{args.dataset} {args.split} {args.metric}, {n} queries, {args.resamples} resamples")
    for r in rows:
        star = "*" if r["p"] < 0.05 else " "
        print(f"{r['a']:>7} - {r['b']:<7} {r['diff']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  p={r['p']:.4f} {star}")
    out = args.results_dir / args.dataset / "analysis" / f"{args.split}_significance_{args.metric}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metric": args.metric, "queries": n,
                               "resamples": args.resamples, "seed": args.seed, "pairs": rows}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
