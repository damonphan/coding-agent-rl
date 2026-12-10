"""Multi-turn coding environment: attempt -> execute -> feedback -> retry."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..policy.base import Message
from ..sandbox import ExecutionResult, Sandbox
from ..tasks import Problem

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Reply with a single ```python code block "
    "containing the complete solution."
)


@dataclass
class Turn:
    completion: str
    code: str
    result: ExecutionResult


@dataclass
class Trajectory:
    problem: Problem
    messages: list[Message] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    reward: float = 0.0
    advantage: float = 0.0  # filled in by the algorithm

    @property
    def final_result(self) -> ExecutionResult | None:
        return self.turns[-1].result if self.turns else None

    @property
    def solved(self) -> bool:
        r = self.final_result
        return r is not None and r.total > 0 and r.passed == r.total


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return m[-1] if m else text


def initial_messages(problem: Problem, mode: str) -> list[Message]:
    if mode == "write":
        user = problem.prompt
    elif mode in ("debug", "repair"):
        if problem.buggy_code is None:
            raise ValueError(f"problem {problem.id} has no buggy_code for mode={mode}")
        user = (f"{problem.prompt}\n\nThe following code is buggy. Find and fix the bug(s):\n"
                f"```python\n{problem.buggy_code}\n```")
    else:
        raise ValueError(f"unknown mode: {mode}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class CodingEnv:
    """Holds the per-episode state for one problem. Stepped by the rollout collector,
    which batches `generate` calls across many envs."""

    def __init__(self, problem: Problem, sandbox: Sandbox, mode: str = "write", max_turns: int = 3):
        self.sandbox = sandbox
        self.max_turns = max_turns
        self.traj = Trajectory(problem=problem, messages=initial_messages(problem, mode))

    @property
    def done(self) -> bool:
        return self.traj.solved or len(self.traj.turns) >= self.max_turns

    def step(self, completion: str) -> None:
        code = extract_code(completion)
        result = self.sandbox.run(code, self.traj.problem.tests)
        self.traj.turns.append(Turn(completion, code, result))
        self.traj.messages.append({"role": "assistant", "content": completion})
        if not self.done:
            self.traj.messages.append({
                "role": "user",
                "content": f"Execution feedback:\n{result.feedback()}\n\nPlease fix your code.",
            })
