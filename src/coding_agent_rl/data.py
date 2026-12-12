"""Problem schema and dataset loading."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Problem:
    """A single programming task.

    In ``write`` mode the model sees ``prompt`` and writes code from scratch; in
    ``debug``/``repair`` mode it also sees ``buggy_code`` and must fix it. ``tests`` is
    Python source defining ``test_*`` functions that run against the solution.
    """

    id: str
    prompt: str
    tests: str
    entry_point: str | None = None
    buggy_code: str | None = None
    reference_solution: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_problems(path: str | Path) -> list[Problem]:
    """Read problems from a JSONL file (one JSON object per line)."""
    problems = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            problems.append(Problem(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"{path}:{lineno}: invalid problem record ({e})") from e
    return problems


class ProblemDataset:
    """In-memory problem pool sampled with a dedicated, seeded RNG."""

    def __init__(self, problems: list[Problem], seed: int = 0):
        if not problems:
            raise ValueError("dataset is empty")
        self.problems = problems
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.problems)

    def __iter__(self) -> Iterator[Problem]:
        return iter(self.problems)

    def sample(self, n: int) -> list[Problem]:
        """``n`` distinct problems, uniformly at random (with replacement across calls)."""
        return self.rng.sample(self.problems, min(n, len(self.problems)))
