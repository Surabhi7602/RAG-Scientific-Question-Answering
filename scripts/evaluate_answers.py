"""CLI: evaluate_answers. Score generated answers with QASPER's official Answer F1 and evidence F1.

Writes results/qasper/{system}/{split}_answer_metrics.json, and the predictions in the official
script's format to runs/qasper/{system}/{split}_predictions_{prompt_version}.jsonl, so they can
also be checked with the original command-line script.
"""
import argparse
import json
from pathlib import Path

from rag.data import qasper
from rag.data.sample import read_qids
from rag.eval.answers import official_prediction, score_answers
from rag.generation.prompt import PROMPT_VERSION
from rag.utils.io import read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Official QASPER Answer F1 for generated answers.")
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--qids-file", type=Path,
                    help="questions to score (e.g. the test sample); default: every answered question")
    ap.add_argument("--prompt-version", default=PROMPT_VERSION)
    ap.add_argument("--require-complete", action="store_true",
                    help="fail before scoring if an expected question is missing or duplicated")
    ap.add_argument("--text-evidence-only", action="store_true",
                    help="ignore table and figure evidence, as the official script's flag does")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/qasper"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/qasper"))
    args = ap.parse_args()

    run_dir = args.runs_dir / args.system
    records = list(read_jsonl(run_dir / f"{args.split}_answers_{args.prompt_version}.jsonl"))
    qids = read_qids(args.qids_file) if args.qids_file else [r["qid"] for r in records]
    if args.require_complete:
        expected = set(qids)
        answered = [r["qid"] for r in records if r["qid"] in expected]
        distinct = set(answered)
        missing = expected - distinct
        if not qids or len(qids) != len(expected) or missing or len(answered) != len(distinct):
            ap.error(f"expected unique answers for all {len(qids)} questions; {len(missing)} missing")
    papers = qasper.load_papers(args.split)

    metrics = {
        "dataset": "qasper", "system": args.system, "split": args.split,
        "model": sorted({r["model"] for r in records}), "prompt_version": args.prompt_version,
        "text_evidence_only": args.text_evidence_only,
        **score_answers(records, papers, qids, args.text_evidence_only),
    }
    write_jsonl(run_dir / f"{args.split}_predictions_{args.prompt_version}.jsonl", (
        {"question_id": r["qid"], "predicted_answer": p["answer"], "predicted_evidence": p["evidence"]}
        for r in records for p in [official_prediction(r)]))
    out = args.results_dir / args.system / f"{args.split}_answer_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
