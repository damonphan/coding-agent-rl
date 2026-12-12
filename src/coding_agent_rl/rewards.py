"""Reward functions: map a finished trajectory to a scalar."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import RewardConfig
    from .env import Trajectory


class RewardFn(ABC):
    """Maps a finished trajectory to a scalar reward."""

    @abstractmethod
    def __call__(self, traj: Trajectory) -> float: ...


class BinaryReward(RewardFn):
    """1.0 iff the final attempt passes every test."""

    def __call__(self, traj: Trajectory) -> float:
        r = traj.final_result
        return float(r is not None and r.total > 0 and r.passed == r.total)


class TestPassRateReward(RewardFn):
    """Fraction of tests passed by the final attempt (dense signal)."""

    def __call__(self, traj: Trajectory) -> float:
        r = traj.final_result
        return r.pass_rate if r is not None else 0.0


class CompositeReward(RewardFn):
    """Weighted sum of shaped terms: test pass rate and a per-extra-turn penalty."""

    def __init__(self, weights: dict[str, float]):
        self.weights = weights

    def __call__(self, traj: Trajectory) -> float:
        r = traj.final_result
        terms = {
            "tests": r.pass_rate if r is not None else 0.0,
            "turn_penalty": -(len(traj.turns) - 1),
        }
        return sum(self.weights.get(k, 0.0) * v for k, v in terms.items())


def build_reward(cfg: RewardConfig) -> RewardFn:
    if cfg.kind == "binary":
        return BinaryReward()
    if cfg.kind == "test_pass_rate":
        return TestPassRateReward()
    if cfg.kind == "composite":
        return CompositeReward(cfg.weights)
    raise ValueError(f"unknown reward kind: {cfg.kind}")
