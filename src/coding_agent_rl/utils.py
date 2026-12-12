"""Seeding, device memory and logging helpers."""

from __future__ import annotations

import logging
import random
import resource
import sys


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (all devices) if they are installed.

    Note that sampling on MPS and some CUDA kernels are not bitwise deterministic,
    so runs with the same seed can still diverge slightly.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators


def memory_stats() -> dict[str, float]:
    """Memory usage in GB: peak process RSS, plus accelerator memory when available."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats = {"mem_peak_rss_gb": peak / (2**30 if sys.platform == "darwin" else 2**20)}
    torch = sys.modules.get("torch")  # only report if torch is already in use
    if torch is not None:
        if torch.cuda.is_available():
            stats["mem_cuda_alloc_gb"] = torch.cuda.memory_allocated() / 2**30
            stats["mem_cuda_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        elif torch.backends.mps.is_available():
            stats["mem_mps_alloc_gb"] = torch.mps.current_allocated_memory() / 2**30
            stats["mem_mps_driver_gb"] = torch.mps.driver_allocated_memory() / 2**30
    return stats


def setup_logging(level: int = logging.INFO, rich: bool = False) -> None:
    """Configure the package logger once; ``rich=True`` routes through Rich's handler."""
    logger = logging.getLogger("coding_agent_rl")
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = False
    if rich:
        from rich.logging import RichHandler

        from .tracking.console import CONSOLE

        handler: logging.Handler = RichHandler(
            console=CONSOLE, show_path=False, markup=False, rich_tracebacks=True
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
        )
    logger.addHandler(handler)
