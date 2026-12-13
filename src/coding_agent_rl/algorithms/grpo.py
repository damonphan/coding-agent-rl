"""Group Relative Policy Optimization (GRPO).

Advantages are rewards normalized within each problem's group of samples, so no value
network is needed. The loss is a PPO-style clipped surrogate over completion tokens,
optionally plus a k3 KL penalty to the starting model.
"""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING, Any

from .base import Algorithm

if TYPE_CHECKING:
    import torch

    from ..config import AlgoConfig
    from ..env import Trajectory
    from ..policies import Policy


def grpo_loss(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor | None,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float,
    kl_coef: float,
    agg: str = "seq_mean",
    norm_tokens: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate (+ optional KL), aggregated per ``agg``.

    ``seq_mean`` averages over each sequence's tokens, then over sequences (GRPO).
    ``token_sum`` sums each sequence's tokens and divides by the constant
    ``norm_tokens`` before averaging over sequences (Dr. GRPO), so long and short
    completions are not weighted differently per token.

    Log-prob tensors and ``mask`` are ``[B, T]``; ``adv`` is ``[B]``.
    Returns the scalar loss and ``{"kl", "clip_frac"}`` statistics.
    """
    import torch

    ratio = torch.exp(new_lp - old_lp)
    a = adv.unsqueeze(1)
    pg = -torch.minimum(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
    if ref_lp is not None and kl_coef > 0:
        d = ref_lp - new_lp
        kl = torch.exp(d) - d - 1  # k3 estimator, always >= 0
    else:
        kl = torch.zeros_like(new_lp)
    per_tok = pg + kl_coef * kl
    if agg == "token_sum":
        loss = ((per_tok * mask).sum(1) / norm_tokens).mean()
    else:
        loss = ((per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
    with torch.no_grad():
        clipped = ((ratio - 1).abs() > clip_eps).float()
        stats = {
            "kl": ((kl * mask).sum() / mask.sum()).item(),
            "clip_frac": ((clipped * mask).sum() / mask.sum()).item(),
        }
    return loss, stats


class GRPO(Algorithm):
    def __init__(self, policy: Policy, cfg: AlgoConfig):
        super().__init__(policy, cfg)
        self.opt = None
        if policy.trainable:
            import torch

            self.opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0)

    def compute_advantages(self, groups: list[list[Trajectory]]) -> None:
        for group in groups:
            rewards = [t.reward for t in group]
            mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
            for t in group:
                if std == 0:
                    t.advantage = 0.0
                elif self.cfg.adv_norm == "none":
                    t.advantage = t.reward - mean
                else:
                    t.advantage = (t.reward - mean) / (std + 1e-6)

    def update(self, groups: list[list[Trajectory]]) -> dict[str, Any]:
        """Compute advantages and take ``ppo_epochs`` optimizer steps.

        A step is skipped, and reported with ``skipped=True`` and a ``skip_reason``,
        when no group has reward variance or the policy is not trainable; loss and
        gradient statistics are then omitted rather than reported as NaN.
        """
        self.compute_advantages(groups)
        trajs = [t for g in groups for t in g]
        metrics: dict[str, Any] = {
            "mean_abs_advantage": statistics.fmean(abs(t.advantage) for t in trajs),
            "frac_groups_with_signal": statistics.fmean(
                any(t.advantage != 0 for t in g) for g in groups
            ),
        }
        # Groups where every sample scored the same carry no signal: skip them.
        samples = [
            (ctx, comp, t.advantage)
            for t in trajs
            if t.advantage != 0
            for ctx, comp in t.training_pairs()
        ]
        metrics["train_sequences"] = len(samples)
        if not self.policy.trainable or self.opt is None:
            return metrics | {"skipped": True, "skip_reason": "policy_not_trainable"}
        if not samples:
            return metrics | {"skipped": True, "skip_reason": "no_reward_variance"}

        import torch

        mb = self.cfg.micro_batch_size
        chunks = [samples[i : i + mb] for i in range(0, len(samples), mb)]

        def lp(chunk, **kw):
            return self.policy.token_logprobs([c[0] for c in chunk], [c[1] for c in chunk], **kw)

        # Rollout-time log-probs ("old") are only needed when we take >1 step per batch.
        old = None
        if self.cfg.ppo_epochs > 1:
            with torch.no_grad():
                old = [lp(c)[0].detach() for c in chunks]

        epochs = self.cfg.ppo_epochs
        totals = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
        for _ in range(epochs):
            self.opt.zero_grad(set_to_none=True)
            for j, chunk in enumerate(chunks):
                ref = lp(chunk, reference=True)[0] if self.cfg.kl_coef > 0 else None
                new, mask = lp(chunk)
                o = old[j] if old is not None else new.detach()
                adv = torch.tensor([c[2] for c in chunk], device=new.device, dtype=new.dtype)
                loss, st = grpo_loss(
                    new,
                    o,
                    ref,
                    adv,
                    mask,
                    self.cfg.clip_eps,
                    self.cfg.kl_coef,
                    agg=self.cfg.loss_agg,
                    norm_tokens=self.cfg.loss_norm_tokens,
                )
                w = len(chunk) / len(samples)
                (loss * w).backward()
                totals["loss"] += loss.item() * w / epochs
                totals["kl"] += st["kl"] * w / epochs
                totals["clip_frac"] += st["clip_frac"] * w / epochs
            gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
            totals["grad_norm"] += gn.item() / epochs
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # MPS hoards freed blocks; return them before generation
        if self.cfg.kl_coef == 0:
            del totals["kl"]  # not computed; reporting 0 would be misleading
        return metrics | {"skipped": False} | totals
