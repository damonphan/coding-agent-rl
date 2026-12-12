"""Rollout collection: run many episodes in lockstep with batched generation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .data import Problem
from .env import CodingEnv, Trajectory
from .policies import Policy
from .rewards import RewardFn
from .sandbox import Sandbox


class RolloutCollector:
    """Runs `group_size` episodes per problem. Each turn, generation is batched across
    every live env and test execution runs in parallel threads (each is a subprocess)."""

    def __init__(
        self,
        policy: Policy,
        sandbox: Sandbox,
        reward_fn: RewardFn,
        mode: str,
        max_turns: int,
        group_size: int,
        max_workers: int = 8,
    ):
        self.policy = policy
        self.sandbox = sandbox
        self.reward_fn = reward_fn
        self.mode = mode
        self.max_turns = max_turns
        self.group_size = group_size
        self.max_workers = max_workers

    def collect(self, problems: list[Problem]) -> list[list[Trajectory]]:
        groups = [
            [CodingEnv(p, self.sandbox, self.mode, self.max_turns) for _ in range(self.group_size)]
            for p in problems
        ]
        envs = [e for g in groups for e in g]
        with ThreadPoolExecutor(self.max_workers) as pool:
            while live := [e for e in envs if not e.done]:
                completions = self.policy.generate([e.traj.messages for e in live])
                list(pool.map(lambda ec: ec[0].step(ec[1]), zip(live, completions, strict=True)))
        for env in envs:
            env.traj.reward = self.reward_fn(env.traj)
        return [[e.traj for e in g] for g in groups]
