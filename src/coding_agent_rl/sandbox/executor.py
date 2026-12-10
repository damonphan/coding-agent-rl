"""Executes model-generated code against tests.

WARNING: SubprocessSandbox is NOT a security boundary. It's fine for trusted
benchmark data during development. Before training on real model output at
scale, replace it with a container / gVisor / firecracker backend.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

# Harness appended after the solution + tests: runs each `test_*` function
# independently so we get a per-test pass rate instead of all-or-nothing.
_HARNESS = '''
import json as _json, traceback as _tb
_results = {}
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        try:
            _fn(); _results[_name] = None
        except Exception:
            _results[_name] = _tb.format_exc(limit=3)
print("__RESULTS__" + _json.dumps(_results))
'''


@dataclass
class ExecutionResult:
    passed: int = 0
    total: int = 0
    timed_out: bool = False
    compile_error: bool = False
    stdout: str = ""
    stderr: str = ""
    failures: dict[str, str] = field(default_factory=dict)
    runtime_s: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def feedback(self, max_chars: int = 1500) -> str:
        """Natural-language feedback shown to the model on the next turn."""
        if self.timed_out:
            return "Execution timed out."
        if self.compile_error or self.total == 0:
            return f"Code failed to run:\n{self.stderr[-max_chars:]}"
        if not self.failures:
            return f"All {self.total} tests passed."
        msg = [f"{self.passed}/{self.total} tests passed. Failures:"]
        msg += [f"- {k}:\n{v}" for k, v in self.failures.items()]
        return "\n".join(msg)[:max_chars]


class Sandbox(ABC):
    @abstractmethod
    def run(self, code: str, tests: str) -> ExecutionResult: ...


class SubprocessSandbox(Sandbox):
    def __init__(self, timeout_s: float = 5.0):
        self.timeout_s = timeout_s

    def run(self, code: str, tests: str) -> ExecutionResult:
        program = f"{code}\n\n{tests}\n\n{_HARNESS}"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "main.py"
            path.write_text(program)
            start = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(path)], cwd=d, capture_output=True,
                    text=True, timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(timed_out=True, runtime_s=self.timeout_s)
            runtime = time.perf_counter() - start
        return _parse(proc.stdout, proc.stderr, runtime)


def _parse(stdout: str, stderr: str, runtime: float) -> ExecutionResult:
    import json
    marker = "__RESULTS__"
    if marker not in stdout:
        return ExecutionResult(compile_error=True, stdout=stdout, stderr=stderr, runtime_s=runtime)
    head, _, tail = stdout.rpartition(marker)
    results: dict[str, str | None] = json.loads(tail.strip().splitlines()[0])
    failures = {k: v for k, v in results.items() if v is not None}
    return ExecutionResult(
        passed=len(results) - len(failures), total=len(results), failures=failures,
        stdout=head, stderr=stderr, runtime_s=runtime,
    )
