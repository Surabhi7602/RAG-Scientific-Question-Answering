"""Read and repair a JSONL answer checkpoint before continuing a single writer."""
import json
from pathlib import Path


def read_checkpoint(path: Path, expected: dict) -> set[str]:
    """Validate prior rows and recover from a write interrupted on the last line."""
    if not path.exists():
        return set()
    done = set()
    with path.open("r+b") as file:
        while line := file.readline():
            terminated = line.endswith(b"\n")
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if terminated:
                    raise ValueError(f"Invalid JSON row in {path} after {len(done)} answers") from None
                file.truncate(file.tell() - len(line))
                print(f"Removed interrupted final row from {path}")
                break
            qid = row["qid"]
            # Older checkpoints recorded the model, system, and prompt version only.
            if any(row.get(key) != value for key, value in expected.items()
                   if key != "generation" or key in row):
                raise ValueError(f"{path}: settings changed for {qid}; move the old checkpoint")
            if qid in done:
                raise ValueError(f"{path}: duplicate answer for {qid}")
            done.add(qid)
            if not terminated:
                file.write(b"\n")
                break
    return done
