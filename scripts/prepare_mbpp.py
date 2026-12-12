"""Download MBPP and convert it to this framework's JSONL format.

Usage: python scripts/prepare_mbpp.py [--out data]
Writes data/mbpp_train.jsonl (train + validation + prompt splits) and data/mbpp_test.jsonl.
The first test assert is shown in the prompt (standard MBPP practice) so the model
knows the function name and signature; all asserts are used for grading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(row: dict) -> dict:
    asserts = row["test_list"]
    setup = row.get("test_setup_code") or ""
    tests = (setup + "\n\n" if setup else "") + "\n\n".join(
        f"def test_{i}():\n    {a.strip()}" for i, a in enumerate(asserts)
    )
    prompt = f"{row['text']}\nYour code should pass this test:\n{asserts[0]}"
    return {
        "id": f"mbpp/{row['task_id']}",
        "prompt": prompt,
        "tests": tests,
        "reference_solution": row["code"],
    }


def main() -> None:
    from datasets import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    ds = load_dataset("google-research-datasets/mbpp", "full")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    splits = {"mbpp_train.jsonl": ["train", "validation", "prompt"], "mbpp_test.jsonl": ["test"]}
    for fname, names in splits.items():
        rows = [convert(r) for n in names for r in ds[n]]
        (out / fname).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"wrote {len(rows)} problems to {out / fname}")


if __name__ == "__main__":
    main()
