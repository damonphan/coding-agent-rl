"""Hugging Face transformers-backed policy. Stub: fill in when wiring up a real model."""
from __future__ import annotations

from .base import Message, Policy


class HFPolicy(Policy):
    def __init__(self, cfg):
        self.cfg = cfg
        # TODO: load tokenizer + model (optionally LoRA via peft), move to device.
        # TODO: optionally a vLLM engine for fast sampling, synced from trainer weights.
        raise NotImplementedError("HFPolicy is not implemented yet")

    def generate(self, conversations: list[list[Message]]) -> list[str]:
        # TODO: apply chat template, batch-generate with temperature/max_new_tokens.
        raise NotImplementedError

    def logprobs(self, conversations, completions):
        # TODO: teacher-forced forward pass, gather token log-probs over completion span.
        raise NotImplementedError
