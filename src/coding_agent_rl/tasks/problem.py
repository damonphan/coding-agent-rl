from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Problem:
    """A single programming task.

    - write:  model gets `prompt`, writes code from scratch.
    - debug/repair: model also gets `buggy_code` and must fix it.
    `tests` is Python source that runs against the solution (asserts).
    """
    id: str
    prompt: str
    tests: str
    entry_point: str | None = None
    buggy_code: str | None = None
    reference_solution: str | None = None
    metadata: dict = field(default_factory=dict)
