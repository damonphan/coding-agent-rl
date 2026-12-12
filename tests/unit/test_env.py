import pytest

from coding_agent_rl.env import CodingEnv, extract_code, initial_messages
from coding_agent_rl.rewards import BinaryReward, CompositeReward, TestPassRateReward
from coding_agent_rl.sandbox import SubprocessSandbox


def test_extract_code_fenced():
    assert extract_code("hi\n```python\nx = 1\n```\n") == "x = 1\n"


def test_extract_code_takes_last_block_and_unterminated():
    assert extract_code("```python\na\n```\n```python\nb\n```") == "b\n"
    assert extract_code("```python\nx = 2\n") == "x = 2\n"


def test_repair_mode_includes_buggy_code(sample_problems):
    p = sample_problems[0]
    msgs = initial_messages(p, "repair")
    assert p.buggy_code in msgs[-1]["content"]


def test_reference_solution_solves_in_one_turn(sample_problems):
    p = sample_problems[0]
    env = CodingEnv(p, SubprocessSandbox(), mode="repair", max_turns=3)
    env.step(f"```python\n{p.reference_solution}```")
    assert env.done and env.traj.solved and env.traj.solved_first_try
    assert TestPassRateReward()(env.traj) == 1.0
    with pytest.raises(RuntimeError):
        env.step("anything")


def test_failed_attempt_gets_feedback_then_repair(sample_problems):
    p = sample_problems[0]
    env = CodingEnv(p, SubprocessSandbox(), mode="write", max_turns=2)
    env.step(f"```python\n{p.buggy_code}```")
    assert not env.done
    assert env.traj.messages[-1]["role"] == "user"
    assert "Execution feedback" in env.traj.messages[-1]["content"]
    env.step(f"```python\n{p.reference_solution}```")
    assert env.traj.solved and not env.traj.solved_first_try
    # Each turn is trained on exactly the context the model saw when producing it.
    (ctx1, _), (ctx2, _) = env.traj.training_pairs()
    assert len(ctx2) == len(ctx1) + 2


def test_reward_functions(sample_problems):
    p = sample_problems[0]
    env = CodingEnv(p, SubprocessSandbox(), max_turns=2)
    env.step(f"```python\n{p.buggy_code}```")
    env.step(f"```python\n{p.reference_solution}```")
    assert BinaryReward()(env.traj) == 1.0
    composite = CompositeReward({"tests": 1.0, "turn_penalty": 0.05})(env.traj)
    assert composite == pytest.approx(0.95)
