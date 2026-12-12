"""coding_agent_rl: reinforcement learning for LLM coding agents with execution feedback."""

from .config import ConfigError, TrainConfig, load_config

__version__ = "0.1.0"
__all__ = ["ConfigError", "TrainConfig", "__version__", "load_config"]
