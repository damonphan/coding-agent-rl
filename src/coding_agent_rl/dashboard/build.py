"""Build a self-contained HTML dashboard from run directories.

The dashboard reads only what training and evaluation already write
(``config.json``, ``metrics.jsonl``, ``samples.jsonl``, ``eval/*.json``), so it works
on finished and in-progress runs alike and needs no server or tracking service.
"""

from __future__ import annotations

import json
import re
import time
from importlib import resources
from pathlib import Path
from typing import Any

from ..evaluation import EvalResult, paired_comparison
from ..tracking.logger import json_safe, read_jsonl

TRAIN_KEYS = (
    "step",
    "reward_mean",
    "solve_rate",
    "first_try_solve_rate",
    "frac_groups_with_signal",
    "train_sequences",
    "loss",
    "grad_norm",
    "time_rollout_s",
    "time_update_s",
    "time_step_s",
    "skipped",
)
EVAL_KEYS = ("eval/pass@1_first_try", "eval/solved_within_turns", "eval/reward_mean")


def discover_runs(root: str | Path) -> list[Path]:
    """Run directories (those containing ``metrics.jsonl``) directly under ``root``."""
    root = Path(root)
    if (root / "metrics.jsonl").exists():
        return [root]
    return sorted(p.parent for p in root.glob("*/metrics.jsonl"))


def _clean_feedback(text: str) -> str:
    # Sandbox tracebacks contain temp-dir paths; keep only the file name.
    text = re.sub(r'File "[^"\n]*/(main|solution)\.py"', r'File "\1.py"', text)
    return re.sub(r'"/(?:var|private|tmp)/[^"\n]*', '"...', text)  # paths cut by truncation


def _load_prompts(paths: list[str], base: Path) -> dict[str, str]:
    prompts: dict[str, str] = {}
    for p in paths:
        for candidate in (Path(p), base / p):
            if p and candidate.is_file():
                for rec in read_jsonl(candidate):
                    prompts[rec["id"]] = rec["prompt"]
                break
    return prompts


def _load_evals(run: Path) -> list[dict[str, Any]]:
    """Full evaluations written by ``car eval``, plus the legacy ``full_eval.json``."""
    evals = []
    for f in sorted((run / "eval").glob("*.json")):
        d = json.loads(f.read_text())
        evals.append(
            {
                "checkpoint": d["checkpoint"],
                "n": d["n"],
                "trained": EvalResult.from_dict(d["trained"]).metrics(),
                "comparison": d.get("comparison"),
            }
        )
    legacy = run / "full_eval.json"
    if legacy.exists() and not any(e["checkpoint"] == "final" for e in evals):
        d = json.loads(legacy.read_text())
        ids = [str(i) for i in range(len(d["base"]))]

        def as_result(rows: list[list[bool]]) -> EvalResult:
            return EvalResult(ids, [r[0] for r in rows], [r[1] for r in rows], [0.0] * len(rows))

        base, trained = as_result(d["base"]), as_result(d["trained"])
        evals.append(
            {
                "checkpoint": "final",
                "n": len(ids),
                "trained": {k: v for k, v in trained.metrics().items() if "reward" not in k},
                "comparison": paired_comparison(base, trained),
            }
        )
    return evals


def load_run(run: Path, repo_root: Path) -> dict[str, Any]:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    rows = read_jsonl(run / "metrics.jsonl")
    train = []
    for r in rows:
        if "reward_mean" not in r:
            continue
        t = {k: r.get(k) for k in TRAIN_KEYS}
        if t["time_update_s"] is None and r.get("time_step_s") and r.get("time_rollout_s"):
            t["time_update_s"] = r["time_step_s"] - r["time_rollout_s"]  # older logs
        if t["skipped"] is None:
            t["skipped"] = r.get("loss") is None and r.get("train_sequences") == 0
        train.append(t)
    evals = [
        {"step": r["step"], **{k: r[k] for k in EVAL_KEYS if k in r}}
        for r in rows
        if "eval/solved_within_turns" in r
    ]

    prompts = _load_prompts(
        [cfg.get("dataset_path", ""), cfg.get("eval_dataset_path", "")], repo_root
    )
    episodes = []
    for s in read_jsonl(run / "samples.jsonl"):
        episodes.append(
            {
                "step": s["step"],
                "id": s["problem"],
                "prompt": prompts.get(s["problem"], ""),
                "reward": s.get("reward"),
                "adv": s.get("advantage"),
                "turns": [
                    {**t, "feedback": _clean_feedback(t.get("feedback", ""))} for t in s["turns"]
                ],
            }
        )

    checkpoints = []
    for d in sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])):
        checkpoints.append({"name": d.name, "step": int(d.name.split("-")[-1])})
    if (run / "final").exists():
        checkpoints.append({"name": "final", "step": cfg.get("steps")})

    return {
        "name": run.name,
        "path": str(run),
        "config": cfg,
        "train": train,
        "evals": evals,
        "full_evals": _load_evals(run),
        "checkpoints": checkpoints,
        "episodes": episodes,
        "modified": (run / "metrics.jsonl").stat().st_mtime,
    }


def build_dashboard(
    runs_root: str | Path = "runs",
    out: str | Path | None = None,
    repo_root: str | Path = ".",
) -> Path:
    """Write the dashboard HTML for every run under ``runs_root``. Returns its path."""
    runs_root = Path(runs_root)
    runs = [load_run(r, Path(repo_root)) for r in discover_runs(runs_root)]
    if not runs:
        raise FileNotFoundError(f"no runs (directories with metrics.jsonl) under {runs_root}")
    data = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "root": str(runs_root),
        "runs": runs,
    }
    blob = json.dumps(json_safe(data), allow_nan=False).replace("</", "<\\/")
    template = resources.files("coding_agent_rl.dashboard").joinpath("template.html").read_text()
    out_path = (
        Path(out) if out else (runs_root if runs_root.is_dir() else Path(".")) / "dashboard.html"
    )
    out_path.write_text(template.replace("__DATA__", blob))
    return out_path
