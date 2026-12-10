from __future__ import annotations

import json
import statistics
from pathlib import Path

from .algorithms import build_algorithm
from .config import TrainConfig
from .policy import build_policy
from .rewards import build_reward
from .rollout import RolloutCollector
from .sandbox import SubprocessSandbox
from .tasks import ProblemDataset, load_jsonl


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.dataset = ProblemDataset(load_jsonl(cfg.dataset_path), seed=cfg.seed)
        self.policy = build_policy(cfg.policy)
        self.algo = build_algorithm(self.policy, cfg.algo)
        self.collector = RolloutCollector(
            policy=self.policy,
            sandbox=SubprocessSandbox(cfg.sandbox.timeout_s),
            reward_fn=build_reward(cfg.reward),
            mode=cfg.env.mode,
            max_turns=cfg.env.max_turns,
            group_size=cfg.algo.group_size,
        )
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    def train(self) -> None:
        log = (self.out / "metrics.jsonl").open("a")
        for step in range(self.cfg.steps):
            problems = self.dataset.sample(self.cfg.batch_size)
            groups = self.collector.collect(problems)
            metrics = self.algo.update(groups)
            trajs = [t for g in groups for t in g]
            metrics |= {
                "step": step,
                "reward_mean": statistics.fmean(t.reward for t in trajs),
                "solve_rate": statistics.fmean(t.solved for t in trajs),
                "turns_mean": statistics.fmean(len(t.turns) for t in trajs),
            }
            print(json.dumps(metrics))
            log.write(json.dumps(metrics) + "\n")
            # TODO: periodic eval on held-out set (pass@k), checkpointing, sample dumps.
        log.close()
        self.policy.save(str(self.out / "final"))
