"""CLI: reparse_answers. Re-read saved model replies with the current parser, without calling the model.

Use after a fix to rag/generation/parse.py. Each record's answer, citations and provenance are
rebuilt from its saved raw reply and retrieved chunk ids; everything else (prompt, settings,
token counts, latency) is unchanged. Then re-run scripts/evaluate_answers.py.
"""
import argparse
from pathlib import Path

from rag.generation.answer import _evidence
from rag.generation.parse import parse_response
from rag.generation.prompt import PROMPT_VERSION
from rag.utils.io import chunk_from_dict, read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-parse saved answers with the current parser.")
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--prompt-version", default=PROMPT_VERSION)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/qasper"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/qasper"))
    args = ap.parse_args()

    path = args.runs_dir / args.system / f"{args.split}_answers_{args.prompt_version}.jsonl"
    records = list(read_jsonl(path))
    needed = {cid for r in records for cid in r["retrieved"]}
    chunks = {c.chunk_id: c for c in map(chunk_from_dict, read_jsonl(args.data_dir / f"{args.split}_chunks.jsonl"))
              if c.chunk_id in needed}

    changed = 0
    for r in records:
        answer, cited, parsed = parse_response(r["raw"], r["retrieved"])
        if (answer, cited, parsed) != (r["answer"], r["cited"], r["parsed_json"]):
            changed += 1
            print(f"{r['qid']}: cited {r['cited']} -> {cited}; answer {answer[:70]!r}")
        r.update(answer=answer, cited=cited, parsed_json=parsed,
                 provenance=[_evidence(chunks[cid], chunks[cid].text) for cid in cited])
    write_jsonl(path, records)
    print(f"{args.system} {args.split}: {changed} of {len(records)} records changed -> {path}")


if __name__ == "__main__":
    main()
