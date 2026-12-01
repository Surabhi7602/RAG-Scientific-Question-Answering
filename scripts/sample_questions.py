"""CLI: sample_questions. Freeze a stratified sample of QASPER questions for answer generation."""
import argparse
from collections import Counter
from pathlib import Path

from rag.data.sample import question_type, stratified_sample
from rag.utils.io import query_from_dict, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a stratified sample of question ids to a file.")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/qasper"))
    ap.add_argument("--out", type=Path, default=None, help="default: configs/qasper_{split}_sample.txt")
    args = ap.parse_args()

    queries = [query_from_dict(d) for d in read_jsonl(args.data_dir / f"{args.split}_queries.jsonl")]
    sample = stratified_sample(queries, args.n, args.seed)
    split_types = Counter(map(question_type, queries))
    sample_types = Counter(map(question_type, sample))

    out = args.out or Path("configs") / f"qasper_{args.split}_sample.txt"
    lines = [
        (f"# {len(sample)} QASPER {args.split} questions, stratified by majority answer type, "
         f"seed {args.seed}. Made by scripts/sample_questions.py; do not edit."),
        "# " + ", ".join(f"{t} {sample_types[t]}/{split_types[t]}" for t in sorted(split_types)),
        *(q.qid for q in sample),
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
