from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import RewardConfig
    from ..env.coding_env import Trajectory


class RewardFn(ABC):
    """Maps a finished trajectory to a scalar reward."""

    @abstractmethod
    def __call__(self, traj: "Trajectory") -> float: ...


def build_reward(cfg: "RewardConfig") -> RewardFn:
    from .functions import BinaryReward, CompositeReward, TestPassRateReward
    if cfg.kind == "binary":
        return BinaryReward()
    if cfg.kind == "test_pass_rate":
        return TestPassRateReward()
    if cfg.kind == "composite":
        return CompositeReward(cfg.weights)
    raise ValueError(f"unknown reward kind: {cfg.kind}")
