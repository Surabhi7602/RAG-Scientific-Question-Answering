"""CLI: by_evidence_type. QASPER retrieval (and answer) quality split by the kind of gold evidence.

Table and figure evidence is indexed as caption chunks (see README). Each answerable question is put
in one group by the kinds of its gold chunks, over all annotators:
- text_only:    every gold chunk is a paragraph
- caption_only: every gold chunk is a table or figure caption
- mixed:        both kinds
Recall@k and MRR use the best-annotator rule (rag/eval/metrics.py). If generated answers exist for the
split, official Answer F1 and evidence F1 are also reported per group over the questions in
--qids-file that fall into it.

Writes results/qasper/analysis/{split}_by_evidence_type.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rag.data import qasper
from rag.data.sample import read_qids
from rag.eval import qasper_official
from rag.eval.answers import answer_f1_per_question, evidence_f1_per_question
from rag.eval.metrics import recall_at_k, reciprocal_rank
from rag.generation.prompt import PROMPT_VERSION
from rag.utils.io import chunk_from_dict, query_from_dict, ranking_from_dict, read_jsonl

GROUPS = ["text_only", "caption_only", "mixed"]


def group_of(gold: list[frozenset[str]], kind: dict[str, str]) -> str:
    kinds = {kind[c] for g in gold for c in g}
    if kinds == {"float"}:
        return "caption_only"
    return "mixed" if "float" in kinds else "text_only"


def main() -> None:
    ap = argparse.ArgumentParser(description="QASPER metrics split by gold evidence type.")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--systems", nargs="+", default=["bm25", "dense", "rrf", "hybrid"])
    ap.add_argument("--qids-file", type=Path, default=Path("configs/qasper_test_sample.txt"))
    ap.add_argument("--prompt-version", default=PROMPT_VERSION)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/qasper"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/qasper"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/qasper"))
    args = ap.parse_args()

    kind = {c.chunk_id: c.kind for c in map(chunk_from_dict, read_jsonl(args.data_dir / f"{args.split}_chunks.jsonl"))}
    queries = [q for q in map(query_from_dict, read_jsonl(args.data_dir / f"{args.split}_queries.jsonl")) if q.gold]
    group = {q.qid: group_of(q.gold, kind) for q in queries}

    out = {"split": args.split, "questions": {g: sum(v == g for v in group.values()) for g in GROUPS},
           "retrieval": {}, "answers": None}
    for s in args.systems:
        ranked = {r.qid: [cid for cid, _ in r.items]
                  for r in map(ranking_from_dict, read_jsonl(args.runs_dir / s / f"{args.split}_ranking.jsonl"))}
        out["retrieval"][s] = {}
        for g in GROUPS:
            qs = [q for q in queries if group[q.qid] == g]
            out["retrieval"][s][g] = {
                "recall@5": float(np.mean([recall_at_k(ranked.get(q.qid, []), q.gold, 5) for q in qs])),
                "recall@10": float(np.mean([recall_at_k(ranked.get(q.qid, []), q.gold, 10) for q in qs])),
                "mrr": float(np.mean([reciprocal_rank(ranked.get(q.qid, []), q.gold) for q in qs])),
            }

    answer_systems = [s for s in args.systems
                      if (args.runs_dir / s / f"{args.split}_answers_{args.prompt_version}.jsonl").exists()]
    if answer_systems and args.qids_file.exists():
        qids = [q for q in read_qids(args.qids_file) if q in group]  # answerable questions only
        gold_all = qasper_official.get_answers_and_evidence(qasper.load_papers(args.split), False)
        gold = {q: gold_all[q] for q in qids}
        out["answers"] = {"questions": {g: sum(group[q] == g for q in qids) for g in GROUPS}}
        for s in answer_systems:
            records = list(read_jsonl(args.runs_dir / s / f"{args.split}_answers_{args.prompt_version}.jsonl"))
            f1, ev = answer_f1_per_question(records, gold), evidence_f1_per_question(records, gold)
            out["answers"][s] = {g: {
                "answer_f1": float(np.mean([f1[q] for q in qids if group[q] == g])),
                "evidence_f1": float(np.mean([ev[q] for q in qids if group[q] == g])),
            } for g in GROUPS}

    path = args.results_dir / "analysis" / f"{args.split}_by_evidence_type.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    n = sum(out["questions"].values())
    print(f"qasper {args.split}: " + ", ".join(f"{g} {c} ({c / n:.1%})" for g, c in out["questions"].items()))
    print(f"{'recall@5 / mrr':<10}" + "".join(f"{g:>22}" for g in GROUPS))
    for s, by_g in out["retrieval"].items():
        print(f"{s:<10}" + "".join(f"{v['recall@5']:>14.3f} / {v['mrr']:.3f}" for v in by_g.values()))
    if out["answers"]:
        print("answers (answer F1 / evidence F1), sample questions: "
              + ", ".join(f"{g} {c}" for g, c in out["answers"]["questions"].items()))
        for s in answer_systems:
            print(f"{s:<10}" + "".join(f"{v['answer_f1']:>14.3f} / {v['evidence_f1']:.3f}"
                                       for v in out["answers"][s].values()))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
