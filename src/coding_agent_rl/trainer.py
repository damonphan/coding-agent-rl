from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from .algorithms import build_algorithm
from .config import TrainConfig
from .env import Trajectory
from .policy import build_policy
from .rewards import build_reward
from .rollout import RolloutCollector
from .sandbox import SubprocessSandbox
from .tasks import ProblemDataset, load_jsonl


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        random.seed(cfg.seed)
        try:
            import torch
            torch.manual_seed(cfg.seed)
        except ImportError:
            pass
        self.dataset = ProblemDataset(load_jsonl(cfg.dataset_path), seed=cfg.seed)
        self.eval_problems = load_jsonl(cfg.eval_dataset_path)[:cfg.eval_size] if cfg.eval_dataset_path else []
        self.policy = build_policy(cfg.policy)
        self.algo = build_algorithm(self.policy, cfg.algo)
        sandbox = SubprocessSandbox(cfg.sandbox.timeout_s, cfg.sandbox.memory_mb)
        reward_fn = build_reward(cfg.reward)
        common = dict(policy=self.policy, sandbox=sandbox, reward_fn=reward_fn, mode=cfg.env.mode,
                      max_turns=cfg.env.max_turns, max_workers=cfg.sandbox.max_workers)
        self.collector = RolloutCollector(group_size=cfg.algo.group_size, **common)
        self.eval_collector = RolloutCollector(group_size=1, **common)
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    def evaluate(self) -> dict[str, float]:
        self.policy.temperature_override = self.cfg.policy.eval_temperature
        try:
            trajs = [g[0] for g in self.eval_collector.collect(self.eval_problems)]
        finally:
            self.policy.temperature_override = None
        return {
            "eval/pass@1_first_try": statistics.fmean(t.solved_first_try for t in trajs),
            "eval/solved_within_turns": statistics.fmean(t.solved for t in trajs),
            "eval/reward_mean": statistics.fmean(t.reward for t in trajs),
        }

    def train(self) -> None:
        metrics_f = (self.out / "metrics.jsonl").open("a")
        samples_f = (self.out / "samples.jsonl").open("a")

        def log(m: dict) -> None:
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
            metrics_f.write(json.dumps(m) + "\n")
            metrics_f.flush()

        if self.eval_problems and self.cfg.eval_every:
            log({"step": 0, **self.evaluate()})

        for step in range(1, self.cfg.steps + 1):
            t0 = time.perf_counter()
            problems = self.dataset.sample(self.cfg.batch_size)
            groups = self.collector.collect(problems)
            t_rollout = time.perf_counter() - t0
            metrics = self.algo.update(groups)
            trajs = [t for g in groups for t in g]
            metrics = {
                "step": step,
                "reward_mean": statistics.fmean(t.reward for t in trajs),
                "solve_rate": statistics.fmean(t.solved for t in trajs),
                "first_try_solve_rate": statistics.fmean(t.solved_first_try for t in trajs),
                "turns_mean": statistics.fmean(len(t.turns) for t in trajs),
                **metrics,
                "time_rollout_s": t_rollout,
                "time_step_s": time.perf_counter() - t0,
            }
            if self.eval_problems and self.cfg.eval_every and step % self.cfg.eval_every == 0:
                metrics |= self.evaluate()
            log(metrics)
            self._dump_sample(samples_f, step, groups)
            if self.cfg.save_every and step % self.cfg.save_every == 0:
                self.policy.save(str(self.out / f"checkpoint-{step}"))

        metrics_f.close()
        samples_f.close()
        self.policy.save(str(self.out / "final"))

    @staticmethod
    def _dump_sample(f, step: int, groups: list[list[Trajectory]]) -> None:
        """One trajectory per step, for eyeballing what the model writes (and reward hacking)."""
        t = random.choice([t for g in groups for t in g])
        f.write(json.dumps({
            "step": step, "problem": t.problem.id, "reward": t.reward, "advantage": t.advantage,
            "turns": [{"code": tu.code, "passed": tu.result.passed, "total": tu.result.total,
                       "feedback": tu.result.feedback()} for tu in t.turns],
        }) + "\n")
        f.flush()
