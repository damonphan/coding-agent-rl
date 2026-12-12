"""Training loop: rollouts -> GRPO update -> periodic evaluation and checkpoints."""

from __future__ import annotations

import json
import logging
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

from .algorithms import build_algorithm
from .config import TrainConfig
from .data import ProblemDataset, load_problems
from .env import Trajectory
from .evaluation import evaluate
from .policies import build_policy
from .rewards import build_reward
from .rollout import RolloutCollector
from .sandbox import SubprocessSandbox
from .tracking import NullUI, RunInfo, RunLogger, TrainingUI
from .utils import memory_stats, seed_everything

log = logging.getLogger(__name__)


class RunExistsError(FileExistsError):
    """The output directory already holds a run."""


def prepare_run_dir(path: str | Path, overwrite: bool = False) -> Path:
    """Create the run directory, refusing to mix logs with an existing run."""
    out = Path(path)
    if (out / "metrics.jsonl").exists():
        if not overwrite:
            raise RunExistsError(
                f"{out} already contains a run; choose another output_dir or pass --overwrite"
            )
        log.warning("overwriting existing run in %s", out)
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


class Trainer:
    def __init__(self, cfg: TrainConfig, ui: TrainingUI | None = None, overwrite: bool = False):
        self.cfg = cfg.validate()
        self.ui = ui or NullUI()
        seed_everything(cfg.seed)
        self.sample_rng = random.Random(cfg.seed)  # picks the logged sample each step

        self.out = prepare_run_dir(cfg.output_dir, overwrite)
        self.dataset = ProblemDataset(load_problems(cfg.dataset_path), seed=cfg.seed)
        self.eval_problems = (
            load_problems(cfg.eval_dataset_path)[: cfg.eval_size] if cfg.eval_dataset_path else []
        )
        self.policy = build_policy(cfg.policy)
        self.algo = build_algorithm(self.policy, cfg.algo)
        self.sandbox = SubprocessSandbox(cfg.sandbox.timeout_s, cfg.sandbox.memory_mb)
        self.reward_fn = build_reward(cfg.reward)
        self.collector = RolloutCollector(
            policy=self.policy,
            sandbox=self.sandbox,
            reward_fn=self.reward_fn,
            mode=cfg.env.mode,
            max_turns=cfg.env.max_turns,
            group_size=cfg.algo.group_size,
            max_workers=cfg.sandbox.max_workers,
        )
        (self.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    @property
    def eval_enabled(self) -> bool:
        return bool(self.eval_problems and self.cfg.eval_every)

    def evaluate(self) -> dict[str, float]:
        """Greedy (``eval_temperature``) evaluation on the held-out subset."""
        result = evaluate(
            self.policy,
            self.eval_problems,
            self.sandbox,
            self.reward_fn,
            mode=self.cfg.env.mode,
            max_turns=self.cfg.env.max_turns,
            temperature=self.cfg.policy.eval_temperature,
            max_workers=self.cfg.sandbox.max_workers,
        )
        return result.metrics()

    def train(self) -> Path:
        """Run the configured number of steps. Returns the path of the final adapter."""
        cfg = self.cfg
        device = str(getattr(self.policy, "device", "cpu"))
        self.ui.start(RunInfo.from_config(cfg, device=device))
        try:
            with RunLogger(self.out) as logger:
                self._loop(logger)
            self.ui.phase("saving")
            final = self.out / "final"
            self.policy.save(str(final))
        except BaseException:
            self.ui.stop()
            raise
        self.ui.finish(str(final))
        return final

    def _loop(self, logger: RunLogger) -> None:
        cfg = self.cfg

        def record(row: dict[str, Any]) -> None:
            logger.log_metrics(row)
            self.ui.log(row)

        if self.eval_enabled:
            self.ui.phase("evaluating")
            t = time.perf_counter()
            record({"step": 0, **self.evaluate(), "time_eval_s": time.perf_counter() - t})

        self.ui.loop_started()
        loop_start = time.perf_counter()
        for step in range(1, cfg.steps + 1):
            t0 = time.perf_counter()
            self.ui.phase("rollout")
            problems = self.dataset.sample(cfg.batch_size)
            groups = self.collector.collect(problems)
            t1 = time.perf_counter()
            self.ui.phase("update")
            update = self.algo.update(groups)
            t2 = time.perf_counter()

            trajs = [t for g in groups for t in g]
            row: dict[str, Any] = {
                "step": step,
                "reward_mean": statistics.fmean(t.reward for t in trajs),
                "solve_rate": statistics.fmean(t.solved for t in trajs),
                "first_try_solve_rate": statistics.fmean(t.solved_first_try for t in trajs),
                "turns_mean": statistics.fmean(len(t.turns) for t in trajs),
                **update,
                "time_rollout_s": t1 - t0,
                "time_update_s": t2 - t1,
                "time_step_s": t2 - t0,
                **memory_stats(),
            }
            if self.eval_enabled and step % cfg.eval_every == 0:
                self.ui.phase("evaluating")
                t = time.perf_counter()
                row |= self.evaluate()
                row["time_eval_s"] = time.perf_counter() - t
            row["elapsed_s"] = time.perf_counter() - loop_start
            record(row)
            logger.log_sample(self._sample(step, groups))

            if cfg.save_every and step % cfg.save_every == 0:
                self.ui.phase("saving")
                path = self.out / f"checkpoint-{step}"
                self.policy.save(str(path))
                self.ui.checkpoint(step, str(path))

    def _sample(self, step: int, groups: list[list[Trajectory]]) -> dict[str, Any]:
        """One random trajectory per step, for reading what the model writes."""
        t = self.sample_rng.choice([t for g in groups for t in g])
        return {
            "step": step,
            "problem": t.problem.id,
            "reward": t.reward,
            "advantage": t.advantage,
            "turns": [
                {
                    "code": tu.code,
                    "passed": tu.result.passed,
                    "total": tu.result.total,
                    "feedback": tu.result.feedback(),
                }
                for tu in t.turns
            ],
        }
