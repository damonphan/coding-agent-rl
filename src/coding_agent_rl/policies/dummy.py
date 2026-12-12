from __future__ import annotations

from .base import Message, Policy


class DummyPolicy(Policy):
    """Returns a fixed stub. Lets the full pipeline run without a GPU or model."""

    def generate(self, conversations: list[list[Message]]) -> list[str]:
        return [
            "```python\ndef solution(*args, **kwargs):\n    return None\n```" for _ in conversations
        ]
