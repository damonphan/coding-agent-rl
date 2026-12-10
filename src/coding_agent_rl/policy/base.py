from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import PolicyConfig

Message = dict[str, str]  # {"role": ..., "content": ...}


class Policy(ABC):
    """The LLM being trained."""

    @abstractmethod
    def generate(self, conversations: list[list[Message]]) -> list[str]:
        """Sample one completion per conversation."""

    def logprobs(self, conversations: list[list[Message]], completions: list[str]) -> Any:
        """Per-token log-probs of `completions` (needed for policy-gradient losses)."""
        raise NotImplementedError

    def parameters(self):
        """Trainable parameters, handed to the optimizer."""
        return []

    def save(self, path: str) -> None:
        pass


def build_policy(cfg: "PolicyConfig") -> Policy:
    if cfg.kind == "dummy":
        from .dummy import DummyPolicy
        return DummyPolicy()
    if cfg.kind == "hf":
        from .hf import HFPolicy
        return HFPolicy(cfg)
    raise ValueError(f"unknown policy kind: {cfg.kind}")
