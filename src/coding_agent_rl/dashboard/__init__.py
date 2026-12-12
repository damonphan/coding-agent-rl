"""Static HTML experiment dashboard built from run logs."""

from .build import build_dashboard, discover_runs, load_run

__all__ = ["build_dashboard", "discover_runs", "load_run"]
