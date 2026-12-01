"""CLI: prepare_data. Parse args and call src/rag; no logic here."""
import argparse
import json
from pathlib import Path

from rag.data import qasper, scifact
from rag.utils.io import chunk_to_dict, query_to_dict, write_jsonl

# How each dataset is loaded and converted, and which splits it has.
# SciFact (BEIR) has no dev split; its train queries serve as our dev split (see rag/data/scifact.py).
DATASETS = {
    "qasper": {"build": lambda split: qasper.build(qasper.load_papers(split)),
               "splits": ["train", "dev", "test"]},
    "scifact": {"build": lambda split: scifact.build(*scifact.load(split)),
                "splits": ["dev", "test"]},
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download (Hugging Face) and process datasets into the shared schema.")
    ap.add_argument("--dataset", choices=DATASETS, default="qasper")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["train", "dev", "test"])
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: data/processed/{dataset}")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    bad = [s for s in args.splits if s not in spec["splits"]]
    if bad:
        ap.error(f"{args.dataset} has splits {spec['splits']}, not {bad}")
    out_dir = args.out_dir or Path("data/processed") / args.dataset

    for split in args.splits:
        chunks, queries, stats = spec["build"](split)
        write_jsonl(out_dir / f"{split}_chunks.jsonl", map(chunk_to_dict, chunks))
        write_jsonl(out_dir / f"{split}_queries.jsonl", map(query_to_dict, queries))
        (out_dir / f"{split}_stats.json").write_text(json.dumps(stats, indent=2))
        print(args.dataset, split, stats)


if __name__ == "__main__":
    main()
