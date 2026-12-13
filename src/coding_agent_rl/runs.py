"""Read run directories into plain data for the web app, snapshots and figures.

Everything here is derived from the files training and evaluation write
(``config.json``, ``metrics.jsonl``, ``samples.jsonl``, ``eval/*.json``), so it works on
finished and in-progress runs alike.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .evaluation import EvalResult, paired_comparison
from .tracking.logger import read_jsonl

TRAIN_KEYS = (
    "step",
    "reward_mean",
    "solve_rate",
    "first_try_solve_rate",
    "frac_groups_with_signal",
    "train_sequences",
    "loss",
    "grad_norm",
    "skipped",
    "time_rollout_s",
    "time_update_s",
    "time_step_s",
    "elapsed_s",
)


def discover_runs(root: str | Path) -> list[Path]:
    """Run directories (containing ``config.json`` or ``metrics.jsonl``) under ``root``."""
    root = Path(root)
    if (root / "metrics.jsonl").exists():
        return [root]
    found = {p.parent for p in root.glob("*/metrics.jsonl")} | {
        p.parent for p in root.glob("*/config.json")
    }
    return sorted(p for p in found if not p.name.startswith("."))


def read_config(run: Path) -> dict[str, Any]:
    path = run / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_metrics(run: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Training rows (selected keys) and evaluation rows from ``metrics.jsonl``."""
    rows = read_jsonl(run / "metrics.jsonl")
    train = []
    for r in rows:
        if "reward_mean" not in r:
            continue
        t = {k: r.get(k) for k in TRAIN_KEYS}
        if t["time_update_s"] is None and r.get("time_step_s") and r.get("time_rollout_s"):
            t["time_update_s"] = r["time_step_s"] - r["time_rollout_s"]  # older logs
        if t["skipped"] is None:  # older logs wrote NaN loss for skipped updates
            t["skipped"] = r.get("loss") is None and r.get("train_sequences") == 0
        train.append(t)
    evals = [
        {
            "step": r["step"],
            "first": r["eval/pass@1_first_try"],
            "within": r["eval/solved_within_turns"],
        }
        for r in rows
        if "eval/solved_within_turns" in r
    ]
    return train, evals


def load_full_evals(run: Path) -> list[dict[str, Any]]:
    """Full evaluations from ``car eval``, plus the legacy ``full_eval.json`` format."""
    evals = []
    for f in sorted((run / "eval").glob("*.json")):
        d = json.loads(f.read_text())
        trained = EvalResult.from_dict(d["trained"]).metrics()
        evals.append(
            {
                "checkpoint": d["checkpoint"],
                "n": d["n"],
                "first": trained["eval/pass@1_first_try"],
                "within": trained["eval/solved_within_turns"],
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
        m = trained.metrics()
        evals.append(
            {
                "checkpoint": "final",
                "n": len(ids),
                "first": m["eval/pass@1_first_try"],
                "within": m["eval/solved_within_turns"],
                "comparison": paired_comparison(base, trained),
            }
        )
    return evals


def list_checkpoints(run: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ckpts = [
        {"name": d.name, "step": int(d.name.split("-")[-1])}
        for d in run.glob("checkpoint-*")
        if d.name.split("-")[-1].isdigit()
    ]
    ckpts.sort(key=lambda c: c["step"])
    if (run / "final").exists():
        ckpts.append({"name": "final", "step": cfg.get("steps")})
    return ckpts


def load_run(run: Path) -> dict[str, Any]:
    """Everything about a run except its episodes."""
    cfg = read_config(run)
    train, evals = load_metrics(run)
    return {
        "name": run.name,
        "config": cfg,
        "model": (cfg.get("policy") or {}).get("model_name")
        or (cfg.get("policy") or {}).get("kind", ""),
        "steps": cfg.get("steps"),
        "step": train[-1]["step"] if train else 0,
        "train": train,
        "evals": evals,
        "full_evals": load_full_evals(run),
        "checkpoints": list_checkpoints(run, cfg),
    }


def clean_feedback(text: str) -> str:
    """Strip sandbox temp-dir paths from tracebacks, keeping file names."""
    text = re.sub(r'File "[^"\n]*/(main|solution)\.py"', r'File "\1.py"', text)
    return re.sub(r'"/(?:var|private|tmp)/[^"\n]*', '"...', text)  # paths cut by truncation


def load_episodes(run: Path, repo_root: Path) -> list[dict[str, Any]]:
    """Logged episodes (one per step) with their problem statements."""
    cfg = read_config(run)
    prompts: dict[str, str] = {}
    for key in ("dataset_path", "eval_dataset_path"):
        p = cfg.get(key) or ""
        for candidate in (Path(p), repo_root / p):
            if p and candidate.is_file():
                prompts.update({r["id"]: r["prompt"] for r in read_jsonl(candidate)})
                break
    return [
        {
            "step": s["step"],
            "id": s["problem"],
            "prompt": prompts.get(s["problem"], ""),
            "reward": s.get("reward"),
            "advantage": s.get("advantage"),
            "turns": [{**t, "feedback": clean_feedback(t.get("feedback", ""))} for t in s["turns"]],
        }
        for s in read_jsonl(run / "samples.jsonl")
    ]
