"""Held-out evaluation and paired comparison between two models."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from math import comb
from typing import Any

from .data import Problem
from .env import Trajectory
from .policies import Policy
from .rewards import RewardFn
from .rollout import RolloutCollector
from .sandbox import Sandbox


@dataclass
class EvalResult:
    """Per-problem outcomes of one evaluation pass (one greedy episode per problem)."""

    problem_ids: list[str]
    first_try: list[bool]
    solved: list[bool]
    reward: list[float]

    def __len__(self) -> int:
        return len(self.problem_ids)

    def metrics(self) -> dict[str, float]:
        return {
            "eval/pass@1_first_try": statistics.fmean(self.first_try),
            "eval/solved_within_turns": statistics.fmean(self.solved),
            "eval/reward_mean": statistics.fmean(self.reward),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EvalResult:
        return cls(**d)


def evaluate(
    policy: Policy,
    problems: list[Problem],
    sandbox: Sandbox,
    reward_fn: RewardFn,
    *,
    mode: str,
    max_turns: int,
    temperature: float,
    max_workers: int = 8,
) -> EvalResult:
    """Run one episode per problem at ``temperature`` (0 = greedy)."""
    trajs = eval_episodes(
        policy,
        problems,
        sandbox,
        reward_fn,
        mode=mode,
        max_turns=max_turns,
        temperature=temperature,
        max_workers=max_workers,
    )
    return EvalResult(
        problem_ids=[t.problem.id for t in trajs],
        first_try=[t.solved_first_try for t in trajs],
        solved=[t.solved for t in trajs],
        reward=[t.reward for t in trajs],
    )


def eval_episodes(
    policy: Policy,
    problems: list[Problem],
    sandbox: Sandbox,
    reward_fn: RewardFn,
    *,
    mode: str,
    max_turns: int,
    temperature: float,
    max_workers: int = 8,
) -> list[Trajectory]:
    """The episodes behind :func:`evaluate`, one per problem, with code and results."""
    collector = RolloutCollector(
        policy=policy,
        sandbox=sandbox,
        reward_fn=reward_fn,
        mode=mode,
        max_turns=max_turns,
        group_size=1,
        max_workers=max_workers,
    )
    previous = policy.temperature_override
    policy.temperature_override = temperature
    try:
        return [g[0] for g in collector.collect(problems)]
    finally:
        policy.temperature_override = previous


def mcnemar_exact_p(gained: int, lost: int) -> float:
    """Two-sided exact McNemar test (binomial sign test on discordant pairs)."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = max(gained, lost)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_comparison(base: EvalResult, new: EvalResult) -> dict[str, dict[str, float]]:
    """Compare two evaluations of the same problems, problem by problem.

    For each metric, reports both accuracies, the problems gained and lost, and the
    exact McNemar p-value. The test is about these two models on this problem set; it
    says nothing about variance across training seeds.
    """
    if base.problem_ids != new.problem_ids:
        raise ValueError("evaluations cover different problems; cannot pair them")
    out = {}
    for key in ("first_try", "solved"):
        b, n = getattr(base, key), getattr(new, key)
        gained = sum(1 for x, y in zip(b, n, strict=True) if not x and y)
        lost = sum(1 for x, y in zip(b, n, strict=True) if x and not y)
        out[key] = {
            "base": statistics.fmean(b),
            "new": statistics.fmean(n),
            "gained": gained,
            "lost": lost,
            "p_value": mcnemar_exact_p(gained, lost),
        }
    return out
