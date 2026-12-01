"""CLI: fuse. Combine saved rankings from several systems with RRF and save the fused rankings."""
import argparse
from pathlib import Path

from rag.retrieval.fusion import drop_zero_scores, fuse
from rag.schema import Ranking
from rag.utils.io import ranking_from_dict, ranking_to_dict, read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse saved rankings with Reciprocal Rank Fusion.")
    ap.add_argument("--dataset", choices=["qasper", "scifact"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--systems", nargs="+", default=["bm25", "dense"])
    ap.add_argument("--name", default="rrf", help="system name for the fused run")
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    runs = {}
    for system in args.systems:
        path = args.runs_dir / args.dataset / system / f"{args.split}_ranking.jsonl"
        runs[system] = {r.qid: r for r in map(ranking_from_dict, read_jsonl(path))}
        if system == "bm25":
            # BM25 scores 0 for chunks sharing no term with the question; their order is arbitrary.
            runs[system] = {qid: drop_zero_scores(r) for qid, r in runs[system].items()}

    qids = list(runs[args.systems[0]])  # every run holds every question of the split
    fused = [
        fuse([runs[s].get(qid, Ranking(qid, s, [])) for s in args.systems],
             system=args.name, k=args.k, depth=args.depth)
        for qid in qids
    ]
    out = args.runs_dir / args.dataset / args.name / f"{args.split}_ranking.jsonl"
    write_jsonl(out, map(ranking_to_dict, fused))
    print(f"{args.dataset} {args.name} {args.split}: fused {' + '.join(args.systems)} "
          f"for {len(fused)} queries -> {out}")


if __name__ == "__main__":
    main()
