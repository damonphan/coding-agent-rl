"""Group Relative Policy Optimization: advantage = reward normalized within each
problem's group of samples, so no value network is needed."""
from __future__ import annotations

import statistics

from .base import Algorithm


class GRPO(Algorithm):
    def compute_advantages(self, groups) -> None:
        for group in groups:
            rewards = [t.reward for t in group]
            mean = statistics.fmean(rewards)
            std = statistics.pstdev(rewards)
            for t in group:
                t.advantage = (t.reward - mean) / (std + 1e-6)

    def update(self, groups) -> dict[str, float]:
        self.compute_advantages(groups)
        trajs = [t for g in groups for t in g]
        # TODO (needs torch + a real policy):
        #   1. Build (messages, assistant completions) pairs; mask out prompt/feedback tokens.
        #   2. new_lp = policy.logprobs(...); old_lp from rollout time; ref_lp from frozen ref model.
        #   3. ratio = exp(new_lp - old_lp); loss = -min(ratio*A, clip(ratio)*A) + kl_coef*KL(new||ref)
        #   4. backward, clip grads, optimizer.step().
        return {
            "loss": float("nan"),
            "mean_abs_advantage": statistics.fmean(abs(t.advantage) for t in trajs),
        }
