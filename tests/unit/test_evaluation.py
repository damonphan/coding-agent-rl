import pytest

from coding_agent_rl.evaluation import EvalResult, evaluate, mcnemar_exact_p, paired_comparison
from coding_agent_rl.policies import DummyPolicy
from coding_agent_rl.rewards import TestPassRateReward
from coding_agent_rl.sandbox import SubprocessSandbox


def test_mcnemar_known_values():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(50, 24) == pytest.approx(0.00337, abs=1e-4)
    assert mcnemar_exact_p(3, 3) == 1.0


def test_paired_comparison_counts():
    ids = ["a", "b", "c", "d"]
    b = [True, False, False, True]
    n = [True, True, True, False]
    base = EvalResult(ids, b, b, [0.0] * 4)
    new = EvalResult(ids, n, n, [0.0] * 4)
    c = paired_comparison(base, new)["solved"]
    assert (c["gained"], c["lost"]) == (2, 1)
    assert c["base"] == 0.5 and c["new"] == 0.75


def test_paired_comparison_requires_same_problems():
    a = EvalResult(["x"], [True], [True], [1.0])
    b = EvalResult(["y"], [True], [True], [1.0])
    with pytest.raises(ValueError):
        paired_comparison(a, b)


def test_evaluate_restores_temperature(sample_problems):
    policy = DummyPolicy()
    policy.temperature_override = 0.7
    res = evaluate(
        policy,
        sample_problems,
        SubprocessSandbox(),
        TestPassRateReward(),
        mode="write",
        max_turns=1,
        temperature=0.0,
    )
    assert len(res) == len(sample_problems)
    assert res.metrics()["eval/solved_within_turns"] == 0.0
    assert policy.temperature_override == 0.7
