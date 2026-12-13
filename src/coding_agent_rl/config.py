"""Typed experiment configuration, loaded from JSON and validated up front."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised for an invalid or inconsistent configuration."""


@dataclass
class SandboxConfig:
    timeout_s: float = 5.0
    memory_mb: int = 1024  # RLIMIT_AS; enforced on Linux, best-effort on macOS
    max_workers: int = 8  # parallel test executions


@dataclass
class EnvConfig:
    mode: str = "write"  # write | debug | repair
    max_turns: int = 3  # attempts per episode, with execution feedback between them


@dataclass
class RewardConfig:
    kind: str = "test_pass_rate"  # test_pass_rate | binary | composite
    weights: dict[str, float] = field(default_factory=lambda: {"tests": 1.0, "turn_penalty": 0.05})


@dataclass
class PolicyConfig:
    kind: str = "dummy"  # dummy | hf
    model_name: str = ""
    adapter_path: str = ""  # optional LoRA adapter to start from (e.g. a checkpoint)
    device: str = "auto"  # auto | cuda | mps | cpu
    dtype: str = "auto"  # auto | float32 | bfloat16 | float16
    lora_r: int = 16  # 0 = full fine-tune
    lora_alpha: int = 32
    gradient_checkpointing: bool = False
    temperature: float = 1.0  # sampling temperature for training rollouts
    # Temperature applied to logits when scoring completions for the loss. 1.0 scores
    # samples under the untempered policy (the original behavior); setting it equal to
    # `temperature` scores them under the distribution they were actually sampled from.
    logprob_temperature: float = 1.0
    eval_temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    max_new_tokens: int = 512
    gen_batch_size: int = 16  # prompts per generate() call


@dataclass
class AlgoConfig:
    kind: str = "grpo"
    group_size: int = 4  # samples per problem
    lr: float = 1e-5
    kl_coef: float = 0.0  # 0 disables the reference-model forward pass
    clip_eps: float = 0.2
    ppo_epochs: int = 1  # optimizer passes per rollout batch
    micro_batch_size: int = 4  # sequences per forward/backward
    max_grad_norm: float = 1.0
    # Advantage normalization: "std" divides by the group's reward std (GRPO);
    # "none" uses reward - group mean only (Dr. GRPO).
    adv_norm: str = "std"
    # Loss aggregation: "seq_mean" averages over each sequence's tokens, then over
    # sequences (GRPO); "token_sum" sums each sequence's token losses and divides by
    # the constant `loss_norm_tokens`, removing the length bias (Dr. GRPO).
    loss_agg: str = "seq_mean"
    loss_norm_tokens: int = 512


_SECTIONS: dict[str, type] = {
    "sandbox": SandboxConfig,
    "env": EnvConfig,
    "reward": RewardConfig,
    "policy": PolicyConfig,
    "algo": AlgoConfig,
}


@dataclass
class TrainConfig:
    dataset_path: str = "data/sample_problems.jsonl"
    eval_dataset_path: str = ""  # empty = no evaluation
    steps: int = 2
    batch_size: int = 2  # problems per step
    eval_every: int = 0  # 0 = never
    eval_size: int = 50  # first N problems of the eval set
    save_every: int = 0  # 0 = only the final adapter
    seed: int = 0
    output_dir: str = "runs/debug"
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainConfig:
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in _SECTIONS:
                if not isinstance(value, dict):
                    raise ConfigError(f"'{key}' must be an object, got {type(value).__name__}")
                kwargs[key] = _build(_SECTIONS[key], value, prefix=f"{key}.")
            else:
                kwargs[key] = value
        return _build(cls, kwargs, prefix="")

    @classmethod
    def from_json(cls, path: str | Path) -> TrainConfig:
        return cls.from_dict(_read_json(path))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self, check_paths: bool = True) -> TrainConfig:
        """Check ranges, enum values and cross-field consistency. Returns self."""
        errors: list[str] = []

        def need(ok: bool, msg: str) -> None:
            if not ok:
                errors.append(msg)

        def choice(value: str, name: str, options: tuple[str, ...]) -> None:
            need(value in options, f"{name}={value!r}; expected one of {', '.join(options)}")

        need(self.steps >= 1, "steps must be >= 1")
        need(self.batch_size >= 1, "batch_size must be >= 1")
        need(self.eval_every >= 0, "eval_every must be >= 0")
        need(self.eval_size >= 1, "eval_size must be >= 1")
        need(self.save_every >= 0, "save_every must be >= 0")
        need(
            not (self.eval_every and not self.eval_dataset_path),
            "eval_every > 0 requires eval_dataset_path",
        )

        need(self.sandbox.timeout_s > 0, "sandbox.timeout_s must be > 0")
        need(self.sandbox.memory_mb > 0, "sandbox.memory_mb must be > 0")
        need(self.sandbox.max_workers >= 1, "sandbox.max_workers must be >= 1")

        choice(self.env.mode, "env.mode", ("write", "debug", "repair"))
        need(self.env.max_turns >= 1, "env.max_turns must be >= 1")

        choice(self.reward.kind, "reward.kind", ("test_pass_rate", "binary", "composite"))

        p = self.policy
        choice(p.kind, "policy.kind", ("dummy", "hf"))
        choice(p.device, "policy.device", ("auto", "cuda", "mps", "cpu"))
        choice(p.dtype, "policy.dtype", ("auto", "float32", "bfloat16", "float16"))
        need(not (p.kind == "hf" and not p.model_name), "policy.model_name is required for hf")
        need(p.lora_r >= 0, "policy.lora_r must be >= 0")
        need(not (p.adapter_path and p.lora_r == 0), "policy.adapter_path requires lora_r > 0")
        need(p.temperature >= 0 and p.eval_temperature >= 0, "temperatures must be >= 0")
        need(p.logprob_temperature > 0, "policy.logprob_temperature must be > 0")
        need(0 < p.top_p <= 1, "policy.top_p must be in (0, 1]")
        need(p.max_new_tokens >= 1, "policy.max_new_tokens must be >= 1")
        need(p.gen_batch_size >= 1, "policy.gen_batch_size must be >= 1")

        a = self.algo
        choice(a.kind, "algo.kind", ("grpo",))
        need(
            a.group_size >= 2,
            "algo.group_size must be >= 2 (GRPO advantages are zero for a group of one)",
        )
        need(a.lr > 0, "algo.lr must be > 0")
        need(a.kl_coef >= 0, "algo.kl_coef must be >= 0")
        need(a.clip_eps > 0, "algo.clip_eps must be > 0")
        need(a.ppo_epochs >= 1, "algo.ppo_epochs must be >= 1")
        need(a.micro_batch_size >= 1, "algo.micro_batch_size must be >= 1")
        need(a.max_grad_norm > 0, "algo.max_grad_norm must be > 0")
        choice(a.adv_norm, "algo.adv_norm", ("std", "none"))
        choice(a.loss_agg, "algo.loss_agg", ("seq_mean", "token_sum"))
        need(a.loss_norm_tokens >= 1, "algo.loss_norm_tokens must be >= 1")

        if check_paths:
            for name in ("dataset_path", "eval_dataset_path"):
                path = getattr(self, name)
                need(not path or Path(path).exists(), f"{name} not found: {path}")
            need(
                not p.adapter_path or Path(p.adapter_path).exists(),
                f"policy.adapter_path not found: {p.adapter_path}",
            )

        if errors:
            raise ConfigError("invalid config:\n  - " + "\n  - ".join(errors))
        return self


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
    """Load a JSON config, apply dotted-key overrides (``{"algo.lr": 1e-5}``), and validate."""
    raw = _read_json(path)
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return TrainConfig.from_dict(raw).validate()


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}: invalid JSON ({e})") from e


def _build(cls: type, values: dict[str, Any], prefix: str) -> Any:
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ConfigError(f"unknown config key(s): {', '.join(prefix + k for k in unknown)}")
    return cls(**values)
