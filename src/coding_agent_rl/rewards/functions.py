from __future__ import annotations

from .base import RewardFn


class BinaryReward(RewardFn):
    """1.0 iff the final attempt passes every test."""

    def __call__(self, traj) -> float:
        r = traj.final_result
        return float(r is not None and r.total > 0 and r.passed == r.total)


class TestPassRateReward(RewardFn):
    """Fraction of tests passed by the final attempt (dense signal)."""

    def __call__(self, traj) -> float:
        r = traj.final_result
        return r.pass_rate if r is not None else 0.0


class CompositeReward(RewardFn):
    """Weighted sum of shaped terms.

    TODO: add terms for code quality (lint), efficiency (runtime),
    improvement across turns (repair delta), and LLM-judge scores.
    """

    def __init__(self, weights: dict[str, float]):
        self.weights = weights

    def __call__(self, traj) -> float:
        r = traj.final_result
        terms = {
            "tests": r.pass_rate if r is not None else 0.0,
            "turn_penalty": -(len(traj.turns) - 1),
        }
        return sum(self.weights.get(k, 0.0) * v for k, v in terms.items())
