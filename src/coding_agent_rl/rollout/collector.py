from __future__ import annotations

from ..env import CodingEnv, Trajectory
from ..policy import Policy
from ..rewards import RewardFn
from ..sandbox import Sandbox
from ..tasks import Problem


class RolloutCollector:
    """Runs `group_size` episodes per problem, batching generation across all live envs.

    TODO: run sandbox executions in a process/thread pool; async generation.
    """

    def __init__(self, policy: Policy, sandbox: Sandbox, reward_fn: RewardFn,
                 mode: str, max_turns: int, group_size: int):
        self.policy = policy
        self.sandbox = sandbox
        self.reward_fn = reward_fn
        self.mode = mode
        self.max_turns = max_turns
        self.group_size = group_size

    def collect(self, problems: list[Problem]) -> list[list[Trajectory]]:
        groups = [[CodingEnv(p, self.sandbox, self.mode, self.max_turns)
                   for _ in range(self.group_size)] for p in problems]
        envs = [e for g in groups for e in g]
        while live := [e for e in envs if not e.done]:
            completions = self.policy.generate([e.traj.messages for e in live])
            for env, c in zip(live, completions):
                env.step(c)
        for env in envs:
            env.traj.reward = self.reward_fn(env.traj)
        return [[e.traj for e in g] for g in groups]
