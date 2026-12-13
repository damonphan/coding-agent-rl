"""Download APPS (introductory, function-call problems) as extra training data.

Usage: python scripts/prepare_apps.py [--out data] [--max-tests 6]
Writes data/apps_train.jsonl and data/mbpp_apps_train.jsonl (MBPP-train + APPS).

APPS (Hendrycks et al., 2021; MIT licence) problems come from Codewars, LeetCode and
similar sites, each with input/output examples and human solutions. Only the training
split's "introductory" problems that call a function (rather than reading stdin) are
used, which matches MBPP's format. Each problem becomes asserts of the form
``assert f(args) == expected``; as in MBPP, the first is shown in the prompt and all
are graded.

A problem is kept only if one of its reference solutions passes every generated test in
this framework's sandbox, which removes malformed examples and ambiguous output formats.
Problems resembling any MBPP *test* problem are dropped so evaluation stays clean.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.set_int_max_str_digits(0)  # some APPS answers are huge integers

MAX_PROMPT_CHARS = 1500
MAX_ASSERT_CHARS = 300


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def mbpp_like(question: str, fn_name: str, mbpp_test: list[dict]) -> bool:
    """True if the APPS problem shares a description 8-gram or function name with
    an MBPP test problem."""
    q = ngrams(question)
    return any(fn_name.lower() == p["fn"].lower() or bool(q & p["grams"]) for p in mbpp_test)


def candidate_tests(fn_name: str, class_based: bool, inputs, outputs, max_tests: int):
    """Two renderings of the asserts: expected values as given, and with single-item
    lists unwrapped (APPS stores some answers as [answer])."""
    call = f"Solution().{fn_name}" if class_based else fn_name
    cases = list(zip(inputs, outputs, strict=False))[:max_tests]
    for unwrap in (False, True):
        asserts = []
        for args, out in cases:
            if not isinstance(args, list):
                return
            if unwrap:
                if not (isinstance(out, list) and len(out) == 1):
                    break
                out = out[0]
            a = f"assert {call}({', '.join(repr(x) for x in args)}) == {out!r}"
            if len(a) > MAX_ASSERT_CHARS:
                break
            asserts.append(a)
        else:
            yield asserts


def convert(row: dict, sandbox, mbpp_test: list[dict], max_tests: int) -> tuple[dict | None, str]:
    try:
        io = json.loads(row["input_output"]) if row["input_output"] else {}
        solutions = json.loads(row["solutions"]) if row["solutions"] else []
    except (ValueError, RecursionError):
        return None, "unparseable"
    fn = io.get("fn_name")
    if row["difficulty"] != "introductory" or not fn:
        return None, "not introductory call-based"
    inputs, outputs = io.get("inputs") or [], io.get("outputs") or []
    if len(inputs) < 3:
        return None, "fewer than 3 tests"
    question = row["question"].strip()
    if len(question) > MAX_PROMPT_CHARS:
        return None, "too long"
    if mbpp_like(question, fn, mbpp_test):
        return None, "resembles an MBPP test problem"
    class_based = "class Solution" in (row.get("starter_code") or "")
    for asserts in candidate_tests(fn, class_based, inputs, outputs, max_tests):
        if len(asserts) < 3:
            continue
        tests = "\n\n".join(f"def test_{i}():\n    {a}" for i, a in enumerate(asserts))
        for sol in solutions[:3]:
            r = sandbox.run(sol, tests)
            if r.total and r.passed == r.total:
                prompt = f"{question}\nYour code should pass this test:\n{asserts[0]}"
                return {
                    "id": f"apps/{row['id']}",
                    "prompt": prompt,
                    "tests": tests,
                    "reference_solution": sol,
                    "metadata": {"source": "apps", "url": row.get("url", "")},
                }, "kept"
    return None, "no reference solution passes"


def main() -> None:
    from collections import Counter

    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from coding_agent_rl.sandbox import SubprocessSandbox

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-tests", type=int, default=6, help="asserts per problem")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)

    mbpp_test_path = out / "mbpp_test.jsonl"
    mbpp_train_path = out / "mbpp_train.jsonl"
    if not mbpp_test_path.exists() or not mbpp_train_path.exists():
        sys.exit("run scripts/prepare_mbpp.py first (needed for decontamination)")
    mbpp_test = []
    for line in mbpp_test_path.read_text().splitlines():
        p = json.loads(line)
        m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", p["prompt"])
        mbpp_test.append({"fn": m.group(1) if m else "", "grams": ngrams(p["prompt"])})

    path = hf_hub_download("codeparrot/apps", "train.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    sandbox = SubprocessSandbox(timeout_s=5.0, memory_mb=1024)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda r: convert(r, sandbox, mbpp_test, args.max_tests), rows))

    kept = [p for p, _ in results if p is not None]
    reasons = Counter(why for _, why in results)
    (out / "apps_train.jsonl").write_text("".join(json.dumps(p) + "\n" for p in kept))
    mixed = mbpp_train_path.read_text() + "".join(json.dumps(p) + "\n" for p in kept)
    (out / "mbpp_apps_train.jsonl").write_text(mixed)
    print(f"APPS train: {len(rows)} problems")
    for why, n in reasons.most_common():
        print(f"  {why:<34} {n}")
    print(f"wrote {len(kept)} problems to {out / 'apps_train.jsonl'}")
    print(f"wrote {len(mixed.splitlines())} problems to {out / 'mbpp_apps_train.jsonl'}")


if __name__ == "__main__":
    main()
