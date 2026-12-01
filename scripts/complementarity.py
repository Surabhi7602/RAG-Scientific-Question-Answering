"""CLI: complementarity. Do BM25 and dense retrieval find different evidence?

Fusion can only beat both baselines if they succeed on different questions. For every answerable
question this checks whether each baseline has a gold chunk (from any annotator, as for MRR) in its
top k, splits the questions into four groups (both, only A, only B, neither), and reports how often
the fused systems find gold evidence in each group. It also reports, over all gold chunks (union of
annotators), how many each baseline alone finds, and how much the two top-k lists overlap.

Writes results/{dataset}/analysis/{split}_complementarity_k{k}.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rag.utils.io import query_from_dict, ranking_from_dict, read_jsonl


def load_top(run: Path, k: int) -> dict[str, list[str]]:
    return {r.qid: [cid for cid, _ in r.items[:k]] for r in map(ranking_from_dict, read_jsonl(run))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Overlap of what BM25 and dense retrieval find.")
    ap.add_argument("--dataset", choices=["qasper", "scifact"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--k", type=int, default=5, help="top k compared (5 = what the generator reads)")
    ap.add_argument("--a", default="bm25")
    ap.add_argument("--b", default="dense")
    ap.add_argument("--fused", nargs="+", default=["rrf", "hybrid"])
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    queries = [q for q in map(query_from_dict, read_jsonl(
        args.data_dir / args.dataset / f"{args.split}_queries.jsonl")) if q.gold]
    run = lambda s: args.runs_dir / args.dataset / s / f"{args.split}_ranking.jsonl"
    systems = [args.a, args.b, *args.fused]
    top = {s: load_top(run(s), args.k) for s in systems}

    groups = {"both": [], f"only_{args.a}": [], f"only_{args.b}": [], "neither": []}
    gold_chunks = {"both": 0, f"only_{args.a}": 0, f"only_{args.b}": 0, "neither": 0}
    overlap = []
    for q in queries:
        gold = frozenset().union(*q.gold)
        tops = {s: set(top[s].get(q.qid, [])) for s in systems}
        hit_a, hit_b = bool(tops[args.a] & gold), bool(tops[args.b] & gold)
        key = "both" if hit_a and hit_b else f"only_{args.a}" if hit_a else f"only_{args.b}" if hit_b else "neither"
        groups[key].append({s: bool(tops[s] & gold) for s in args.fused})
        for c in gold:
            in_a, in_b = c in tops[args.a], c in tops[args.b]
            gold_chunks["both" if in_a and in_b else f"only_{args.a}" if in_a
                        else f"only_{args.b}" if in_b else "neither"] += 1
        overlap.append(len(tops[args.a] & tops[args.b]) / args.k)

    n, n_gold = len(queries), sum(gold_chunks.values())
    out = {
        "dataset": args.dataset, "split": args.split, "k": args.k, "a": args.a, "b": args.b,
        "questions": n,
        "hit_rule": "a question is a hit if any annotator's gold chunk is in the top k",
        "questions_by_group": {
            g: {"count": len(rows), "share": len(rows) / n,
                **{f"{s}_hit_rate": float(np.mean([r[s] for r in rows])) if rows else None
                   for s in args.fused}}
            for g, rows in groups.items()
        },
        "hit_rate": {
            args.a: (len(groups["both"]) + len(groups[f"only_{args.a}"])) / n,
            args.b: (len(groups["both"]) + len(groups[f"only_{args.b}"])) / n,
            f"{args.a}_or_{args.b}": 1 - len(groups["neither"]) / n,
            **{s: float(np.mean([r[s] for rows in groups.values() for r in rows])) for s in args.fused},
        },
        "gold_chunks_by_group": {g: {"count": c, "share": c / n_gold} for g, c in gold_chunks.items()},
        "mean_topk_overlap": float(np.mean(overlap)),
    }
    path = args.results_dir / args.dataset / "analysis" / f"{args.split}_complementarity_k{args.k}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    print(f"{args.dataset} {args.split}, {n} questions, top {args.k}; "
          f"mean overlap of {args.a}/{args.b} top-k: {out['mean_topk_overlap']:.2f}")
    for g, v in out["questions_by_group"].items():
        rates = "  ".join(f"{s} {v[f'{s}_hit_rate']:.2f}" for s in args.fused if v[f"{s}_hit_rate"] is not None)
        print(f"  {g:<12} {v['count']:>5} ({v['share']:.1%})  {rates}")
    print("  hit rate: " + "  ".join(f"{s} {r:.3f}" for s, r in out["hit_rate"].items()))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
