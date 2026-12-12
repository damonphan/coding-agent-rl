"""Executes model-generated code against tests in a separate Python process.

Protections: isolated interpreter (-I), throwaway working dir, scrubbed environment,
CPU / file-size / memory rlimits, wall-clock timeout that kills the whole process
group, and a per-run nonce so the solution can't simply print fake test results.

This is still NOT a security boundary: the code can read your files and use the
network. For untrusted models or long runs, swap in a container backend
(Docker / gVisor / firecracker) behind the same `Sandbox` interface.
"""

from __future__ import annotations

import ast
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

_PRELUDE = """
import resource as _r
for _k, _v in ((_r.RLIMIT_CPU, {cpu}), (_r.RLIMIT_FSIZE, {fsize}), (_r.RLIMIT_AS, {mem})):
    try:
        _r.setrlimit(_k, (_v, _v))
    except (ValueError, OSError):
        pass
del _r, _k, _v
"""

# Runs each expected `test_*` function (found by parsing the tests, so helper functions
# in the solution that happen to be named test_* are ignored) -> per-test pass rate.
_HARNESS = """
import json as _json, os as _os, traceback as _tb
_results = {{}}
for _name in {names!r}:
    _fn = globals().get(_name)
    try:
        if not callable(_fn):
            raise RuntimeError("test did not run")
        _fn(); _results[_name] = None
    except BaseException:
        _results[_name] = _tb.format_exc(limit=3)
print("__RESULTS_" + _os.environ["CAR_NONCE"] + "__" + _json.dumps(_results), flush=True)
"""


@dataclass
class ExecutionResult:
    """Outcome of running one solution against its tests."""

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
            return "Execution timed out (possible infinite loop or very slow code)."
        if self.compile_error or self.total == 0:
            return f"Code failed to run:\n{self.stderr[-max_chars:]}"
        if not self.failures:
            return f"All {self.total} tests passed."
        msg = [f"{self.passed}/{self.total} tests passed. Failures:"]
        msg += [f"- {k}:\n{v}" for k, v in self.failures.items()]
        return "\n".join(msg)[:max_chars]


class Sandbox(ABC):
    """Runs a solution against a test module and reports per-test results."""

    @abstractmethod
    def run(self, code: str, tests: str) -> ExecutionResult: ...


def expected_test_names(tests: str) -> set[str]:
    """Names of the top-level ``test_*`` functions declared in ``tests``."""
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return set()
    return {
        n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    }


class SubprocessSandbox(Sandbox):
    """Runs each attempt in a fresh ``python -I`` process with resource limits."""

    def __init__(self, timeout_s: float = 5.0, memory_mb: int = 1024, max_output: int = 20_000):
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.max_output = max_output

    def run(self, code: str, tests: str) -> ExecutionResult:
        prelude = _PRELUDE.format(
            cpu=int(self.timeout_s) + 1, fsize=4 * 2**20, mem=self.memory_mb * 2**20
        )
        names = sorted(expected_test_names(tests))
        harness = _HARNESS.format(names=names)
        # The solution runs from its own file with __name__ != "__main__", so example
        # usage under `if __name__ == "__main__":` doesn't run (and can't crash grading).
        loader = (
            '__name__ = "solution"\n'
            'exec(compile(open("solution.py").read(), "solution.py", "exec"))\n'
            '__name__ = "__main__"\n'
        )
        program = f"{prelude}\n{loader}\n{tests}\n\n{harness}"
        nonce = secrets.token_hex(8)
        env = {"PATH": "/usr/bin:/bin", "CAR_NONCE": nonce, "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "main.py"
            path.write_text(program)
            (Path(d) / "solution.py").write_text(code)
            # Output goes to files, not pipes: RLIMIT_FSIZE caps them, so code that prints
            # in a loop can't balloon this (parent) process's memory.
            out_path, err_path = Path(d) / "stdout.txt", Path(d) / "stderr.txt"
            start = time.perf_counter()
            with out_path.open("wb") as out_f, err_path.open("wb") as err_f:
                proc = subprocess.Popen(
                    [sys.executable, "-I", str(path)],
                    cwd=d,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
                try:
                    proc.wait(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    _kill_group(proc)
                    proc.wait()
                    return ExecutionResult(timed_out=True, runtime_s=self.timeout_s)
            runtime = time.perf_counter() - start
            stdout, stderr = _tail(out_path, self.max_output), _tail(err_path, self.max_output)
        return _parse(stdout, stderr, runtime, nonce, set(names))


def _tail(path: Path, n: int) -> str:
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - n))
        return f.read().decode("utf-8", errors="replace")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _parse(
    stdout: str, stderr: str, runtime: float, nonce: str, expected: set[str]
) -> ExecutionResult:
    marker = f"__RESULTS_{nonce}__"
    if marker not in stdout:
        return ExecutionResult(compile_error=True, stdout=stdout, stderr=stderr, runtime_s=runtime)
    head, _, tail = stdout.rpartition(marker)
    try:
        results: dict[str, str | None] = json.loads(tail.strip().splitlines()[0])
    except (json.JSONDecodeError, IndexError):
        return ExecutionResult(compile_error=True, stdout=stdout, stderr=stderr, runtime_s=runtime)
    # Every expected test must have run; anything missing counts as a failure.
    for name in expected - results.keys():
        results[name] = "test did not run"
    failures = {k: v for k, v in results.items() if v is not None}
    return ExecutionResult(
        passed=len(results) - len(failures),
        total=len(results),
        failures=failures,
        stdout=head,
        stderr=stderr,
        runtime_s=runtime,
    )
