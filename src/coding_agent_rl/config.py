"""Typed configuration. Loaded from JSON so the skeleton has no extra deps."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class SandboxConfig:
    timeout_s: float = 5.0
    memory_mb: int = 512  # TODO: enforce (rlimit / container)


@dataclass
class EnvConfig:
    mode: str = "write"          # write | debug | repair
    max_turns: int = 3           # attempts per episode (feedback between turns)


@dataclass
class RewardConfig:
    kind: str = "test_pass_rate"  # test_pass_rate | binary | composite
    weights: dict[str, float] = field(default_factory=lambda: {"tests": 1.0, "turn_penalty": 0.05})


@dataclass
class PolicyConfig:
    kind: str = "dummy"           # dummy | hf
    model_name: str = ""
    temperature: float = 0.8
    max_new_tokens: int = 512


@dataclass
class AlgoConfig:
    kind: str = "grpo"            # grpo | reinforce | ppo
    group_size: int = 4           # samples per problem (GRPO)
    lr: float = 1e-6
    kl_coef: float = 0.02


@dataclass
class TrainConfig:
    dataset_path: str = "data/sample_problems.jsonl"
    steps: int = 2
    batch_size: int = 2           # problems per step
    seed: int = 0
    output_dir: str = "runs/default"
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        raw = json.loads(Path(path).read_text())
        sub = {"sandbox": SandboxConfig, "env": EnvConfig, "reward": RewardConfig,
               "policy": PolicyConfig, "algo": AlgoConfig}
        kwargs = {k: (sub[k](**v) if k in sub else v) for k, v in raw.items()}
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return asdict(self)
