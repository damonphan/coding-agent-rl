from coding_agent_rl.algorithms import GRPO
from coding_agent_rl.config import AlgoConfig, TrainConfig
from coding_agent_rl.env import CodingEnv, extract_code
from coding_agent_rl.policy import DummyPolicy
from coding_agent_rl.rewards import TestPassRateReward
from coding_agent_rl.sandbox import SubprocessSandbox
from coding_agent_rl.tasks import load_jsonl
from coding_agent_rl.trainer import Trainer


def test_extract_code():
    assert extract_code("hi\n```python\nx = 1\n```\n") == "x = 1\n"


def test_env_solves_with_reference():
    p = load_jsonl("data/sample_problems.jsonl")[0]
    env = CodingEnv(p, SubprocessSandbox(), mode="repair", max_turns=3)
    env.step(f"```python\n{p.reference_solution}```")
    assert env.done and env.traj.solved
    assert TestPassRateReward()(env.traj) == 1.0


def test_grpo_advantages_zero_mean():
    p = load_jsonl("data/sample_problems.jsonl")[0]
    group = []
    for code in [p.reference_solution, p.buggy_code]:
        env = CodingEnv(p, SubprocessSandbox(), max_turns=1)
        env.step(code)
        env.traj.reward = TestPassRateReward()(env.traj)
        group.append(env.traj)
    GRPO(DummyPolicy(), AlgoConfig()).compute_advantages([group])
    assert group[0].advantage > 0 > group[1].advantage


def test_trainer_smoke(tmp_path):
    cfg = TrainConfig(steps=1, output_dir=str(tmp_path))
    Trainer(cfg).train()
    assert (tmp_path / "metrics.jsonl").exists()
