"""Typed configuration. Loaded from JSON so the core has no extra deps."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class SandboxConfig:
    timeout_s: float = 5.0
    memory_mb: int = 1024        # RLIMIT_AS; enforced on Linux, best-effort on macOS
    max_workers: int = 8         # parallel test executions


@dataclass
class EnvConfig:
    mode: str = "write"          # write | debug | repair
    max_turns: int = 3           # attempts per episode (execution feedback between turns)


@dataclass
class RewardConfig:
    kind: str = "test_pass_rate"  # test_pass_rate | binary | composite
    weights: dict[str, float] = field(default_factory=lambda: {"tests": 1.0, "turn_penalty": 0.05})


@dataclass
class PolicyConfig:
    kind: str = "dummy"           # dummy | hf
    model_name: str = ""
    device: str = "auto"          # auto | cuda | mps | cpu
    dtype: str = "auto"           # auto | float32 | bfloat16 | float16
    lora_r: int = 16              # 0 = full fine-tune
    lora_alpha: int = 32
    gradient_checkpointing: bool = False
    temperature: float = 1.0       # sampling temperature for training rollouts
    eval_temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    max_new_tokens: int = 512
    gen_batch_size: int = 16      # prompts per generate() call


@dataclass
class AlgoConfig:
    kind: str = "grpo"
    group_size: int = 4           # samples per problem
    lr: float = 1e-5
    kl_coef: float = 0.0          # 0 disables the reference-model forward pass
    clip_eps: float = 0.2
    ppo_epochs: int = 1           # optimizer passes per rollout batch
    micro_batch_size: int = 4     # sequences per forward/backward
    max_grad_norm: float = 1.0


@dataclass
class TrainConfig:
    dataset_path: str = "data/sample_problems.jsonl"
    eval_dataset_path: str = ""   # empty = no eval
    steps: int = 2
    batch_size: int = 2           # problems per step
    eval_every: int = 0           # 0 = never
    eval_size: int = 50
    save_every: int = 0           # 0 = only at the end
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
        return cls(**{k: (sub[k](**v) if k in sub else v) for k, v in raw.items()})

    def to_dict(self) -> dict:
        return asdict(self)
