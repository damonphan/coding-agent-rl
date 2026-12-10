from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

from .problem import Problem


def load_jsonl(path: str | Path) -> list[Problem]:
    problems = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            problems.append(Problem(**json.loads(line)))
    return problems


class ProblemDataset:
    """Simple in-memory dataset. TODO: adapters for HumanEval / MBPP / SWE-style repos,
    curriculum sampling by difficulty, and synthetic bug injection for repair mode."""

    def __init__(self, problems: list[Problem], seed: int = 0):
        self.problems = problems
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.problems)

    def sample(self, n: int) -> list[Problem]:
        return self.rng.sample(self.problems, min(n, len(self.problems)))

    def __iter__(self) -> Iterator[Problem]:
        return iter(self.problems)
