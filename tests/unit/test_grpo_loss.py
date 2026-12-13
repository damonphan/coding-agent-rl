import pytest

torch = pytest.importorskip("torch")

from coding_agent_rl.algorithms.grpo import grpo_loss  # noqa: E402


def test_gradient_pushes_toward_positive_advantage():
    logits = torch.zeros(2, 3, requires_grad=True)  # stand-in for per-token log-probs
    new = logits
    old = logits.detach()
    adv = torch.tensor([1.0, -1.0])
    mask = torch.ones(2, 3)
    loss, _ = grpo_loss(new, old, None, adv, mask, clip_eps=0.2, kl_coef=0.0)
    loss.backward()
    # Descending the loss should raise log-probs of the good sample, lower the bad one.
    assert (logits.grad[0] < 0).all() and (logits.grad[1] > 0).all()


def test_mask_excludes_padding():
    new = torch.zeros(1, 4, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    loss, _ = grpo_loss(new, new.detach(), None, torch.tensor([1.0]), mask, 0.2, 0.0)
    loss.backward()
    assert (new.grad[0, 2:] == 0).all() and (new.grad[0, :2] != 0).all()


def test_kl_zero_when_equal_to_reference():
    new = torch.randn(2, 5)
    _, st = grpo_loss(new, new, new.clone(), torch.tensor([1.0, -1.0]), torch.ones(2, 5), 0.2, 0.1)
    assert st["kl"] == pytest.approx(0.0, abs=1e-6)


def test_token_sum_removes_length_weighting():
    # Two sequences, lengths 1 and 3. seq_mean gives each token of the short one 3x the
    # weight of a token in the long one; token_sum weights every token equally.
    new = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    adv = torch.tensor([1.0, 1.0])
    loss, _ = grpo_loss(
        new, new.detach(), None, adv, mask, 0.2, 0.0, agg="token_sum", norm_tokens=4
    )
    loss.backward()
    g = new.grad
    assert torch.allclose(g[0, 2], g[1, 0]) and torch.allclose(g[1, 0], g[1, 2])
    assert loss.item() == pytest.approx(-(1 + 3) / 4 / 2)


def test_seq_mean_is_default_behavior():
    new = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    a, _ = grpo_loss(new, new.detach(), None, torch.tensor([1.0, 1.0]), mask, 0.2, 0.0)
    b, _ = grpo_loss(
        new, new.detach(), None, torch.tensor([1.0, 1.0]), mask, 0.2, 0.0, agg="seq_mean"
    )
    assert a.item() == b.item() == pytest.approx(-1.0)
