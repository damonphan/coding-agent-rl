from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import AlgoConfig
    from ..env import Trajectory
    from ..policy import Policy


class Algorithm(ABC):
    def __init__(self, policy: "Policy", cfg: "AlgoConfig"):
        self.policy = policy
        self.cfg = cfg

    @abstractmethod
    def compute_advantages(self, groups: list[list["Trajectory"]]) -> None:
        """Set `traj.advantage` in place."""

    @abstractmethod
    def update(self, groups: list[list["Trajectory"]]) -> dict[str, float]:
        """One optimization step on the policy. Returns metrics."""


def build_algorithm(policy, cfg) -> Algorithm:
    from .grpo import GRPO
    if cfg.kind == "grpo":
        return GRPO(policy, cfg)
    # TODO: REINFORCE w/ baseline, PPO (needs value head), RLOO, DPO-from-rollouts.
    raise ValueError(f"unknown algorithm: {cfg.kind}")
