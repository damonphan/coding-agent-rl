# coding-agent-rl

Skeleton framework for training an LLM to write, debug, and repair code with reinforcement learning.
The model attempts a problem, its code is executed against tests, it receives a reward, and the policy is updated.

## Loop

```
ProblemDataset ──sample──▶ RolloutCollector ──▶ CodingEnv (per sample, multi-turn)
                                │                  attempt → Sandbox.run → feedback → retry
                                ▼
                            RewardFn(trajectory) ──▶ Algorithm (GRPO) ──▶ Policy update
```

| Module | Role | Status |
|---|---|---|
| `tasks/` | `Problem` schema, JSONL loader | working |
| `sandbox/` | Runs code + tests, per-test results, timeout | working (subprocess, **not secure**) |
| `env/` | Multi-turn episode, modes `write` / `debug` / `repair` | working |
| `rewards/` | binary, pass-rate, composite | working, extend |
| `rollout/` | Batched group sampling | working (serial execution) |
| `algorithms/` | GRPO advantages | advantages done, **loss/update TODO** |
| `policy/` | `DummyPolicy`, `HFPolicy` | **HF model TODO** |
| `trainer.py`, `cli.py` | Training loop, metrics logging | working |

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/car-train --config configs/default.json   # runs end-to-end with DummyPolicy
```

## Next steps
1. Implement `HFPolicy.generate` / `logprobs` (optionally vLLM for sampling).
2. Implement the GRPO clipped loss + KL to a frozen reference in `GRPO.update`.
3. Replace `SubprocessSandbox` with a container-based sandbox before running real model output.
4. Add dataset adapters (HumanEval, MBPP, synthetic bug injection for repair), eval (pass@k), checkpointing.
