from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import PolicyConfig

Message = dict[str, str]  # {"role": ..., "content": ...}


class Policy(ABC):
    """The LLM being trained."""

    trainable: bool = False
    temperature_override: float | None = None

    @abstractmethod
    def generate(self, conversations: list[list[Message]]) -> list[str]:
        """Sample one completion per conversation."""

    def token_logprobs(self, conversations: list[list[Message]], completions: list[str],
                       reference: bool = False) -> tuple[Any, Any]:
        """Log-probs of each completion token given its conversation.

        Returns (logprobs, mask), both [batch, max_completion_len], right-padded.
        With reference=True, uses the frozen starting model (for the KL penalty).
        """
        raise NotImplementedError

    def parameters(self) -> list:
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
