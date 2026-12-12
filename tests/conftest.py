from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _repo_root_cwd(monkeypatch):
    """Configs use repo-relative paths; run every test from the repository root."""
    monkeypatch.chdir(ROOT)


@pytest.fixture
def sample_problems():
    from coding_agent_rl.data import load_problems

    return load_problems(ROOT / "data" / "sample_problems.jsonl")
