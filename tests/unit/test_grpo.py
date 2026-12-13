import pytest

from coding_agent_rl.algorithms import GRPO
from coding_agent_rl.config import AlgoConfig
from coding_agent_rl.env import CodingEnv
from coding_agent_rl.policies import DummyPolicy
from coding_agent_rl.rewards import TestPassRateReward
from coding_agent_rl.sandbox import SubprocessSandbox


def _traj(problem, code):
    env = CodingEnv(problem, SubprocessSandbox(), max_turns=1)
    env.step(code)
    env.traj.reward = TestPassRateReward()(env.traj)
    return env.traj


def test_advantages_are_group_relative(sample_problems):
    p = sample_problems[0]
    group = [_traj(p, p.reference_solution), _traj(p, p.buggy_code)]
    GRPO(DummyPolicy(), AlgoConfig()).compute_advantages([group])
    assert group[0].advantage > 0 > group[1].advantage
    assert abs(group[0].advantage + group[1].advantage) < 1e-6


def test_equal_rewards_give_zero_advantage(sample_problems):
    p = sample_problems[0]
    group = [_traj(p, p.reference_solution), _traj(p, p.reference_solution)]
    GRPO(DummyPolicy(), AlgoConfig()).compute_advantages([group])
    assert all(t.advantage == 0 for t in group)


def test_skipped_update_is_explicit(sample_problems):
    p = sample_problems[0]
    group = [_traj(p, p.reference_solution), _traj(p, p.buggy_code)]
    m = GRPO(DummyPolicy(), AlgoConfig()).update([group])
    assert m["skipped"] is True and m["skip_reason"] == "policy_not_trainable"
    assert "loss" not in m and "grad_norm" not in m


def test_adv_norm_none_is_mean_centered_only(sample_problems):
    p = sample_problems[0]
    group = [_traj(p, p.reference_solution), _traj(p, p.buggy_code)]
    GRPO(DummyPolicy(), AlgoConfig(adv_norm="none")).compute_advantages([group])
    r = [t.reward for t in group]
    mean = sum(r) / 2
    assert [t.advantage for t in group] == pytest.approx([x - mean for x in r])
