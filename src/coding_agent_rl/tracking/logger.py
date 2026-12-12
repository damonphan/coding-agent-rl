"""Structured run logs: ``metrics.jsonl`` and ``samples.jsonl``.

These files are the source of truth for a run; the console UI and the dashboard are
views over them. Non-finite floats are written as ``null`` so every line is valid JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def json_safe(value: Any) -> Any:
    """Recursively replace NaN/inf with ``None``."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file, tolerating NaN literals written by older versions."""
    path = Path(path)
    if not path.exists():
        return []
    return [json_safe(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


class RunLogger:
    """Appends metric rows and sample trajectories to a run directory."""

    def __init__(self, out_dir: str | Path):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._metrics = (out / "metrics.jsonl").open("a")
        self._samples = (out / "samples.jsonl").open("a")

    def log_metrics(self, row: dict[str, Any]) -> None:
        self._write(self._metrics, row)

    def log_sample(self, row: dict[str, Any]) -> None:
        self._write(self._samples, row)

    @staticmethod
    def _write(f, row: dict[str, Any]) -> None:
        f.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
        f.flush()

    def close(self) -> None:
        self._metrics.close()
        self._samples.close()

    def __enter__(self) -> RunLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
