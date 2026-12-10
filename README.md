# coding-agent-rl

A small reinforcement-learning framework that trains an LLM to write, debug and repair code.
The model attempts a problem, its code is run against tests, it gets a reward, and GRPO updates the model.
It runs on a single Mac (Apple Silicon) or an NVIDIA GPU.

## The loop

```
ProblemDataset ──sample──▶ RolloutCollector ──▶ CodingEnv  (×group_size per problem, multi-turn)
                                │                  attempt → Sandbox.run → feedback → retry
                                ▼
                            RewardFn(trajectory) ──▶ GRPO (group-relative advantages,
                                                     clipped loss, optional KL) ──▶ LoRA update
```

| Module | What it does |
|---|---|
| `tasks/` | `Problem` schema and JSONL loader. `scripts/prepare_mbpp.py` converts MBPP. |
| `sandbox/` | Runs solution + tests in a separate process: per-test results, timeout that kills the process group, CPU/memory/file rlimits, scrubbed env, nonce-protected results. |
| `env/` | Multi-turn episodes in `write`, `debug` or `repair` mode; failed attempts get the test output as feedback. |
| `rewards/` | `binary`, `test_pass_rate`, `composite` (with a turn penalty). |
| `rollout/` | Batches generation across all live episodes and runs tests in parallel. |
| `policy/` | `HFPolicy`: any Hugging Face chat model, LoRA via peft, CUDA/MPS/CPU. `DummyPolicy` for tests. |
| `algorithms/` | GRPO: group-normalized advantages, PPO-clipped token loss, k3 KL to the starting model (adapter disabled, so no second copy). |
| `trainer.py` | Training loop, greedy eval on a held-out set, checkpoints, `metrics.jsonl` and `samples.jsonl` per run. |

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[train,dev]'
.venv/bin/pytest -q

.venv/bin/car-train --config configs/default.json     # pipeline check, no model (seconds)
.venv/bin/car-train --config configs/smoke_hf.json    # real model, 3 steps on toy problems (~1 min)

.venv/bin/python scripts/prepare_mbpp.py              # writes data/mbpp_{train,test}.jsonl
.venv/bin/car-train --config configs/mac_qwen05b.json # Qwen2.5-Coder-0.5B + LoRA on MBPP
```

Each run writes to `runs/<name>/`:
- `metrics.jsonl`: per step reward, solve rate, loss, KL, clip fraction, timings, and eval scores.
- `samples.jsonl`: one full trajectory per step. Read these to catch reward hacking.
- `checkpoint-N/`, `final/`: LoRA adapters.

## Metrics to watch

- `eval/pass@1_first_try`: greedy solve rate on held-out MBPP problems. This is the number that should go up.
- `frac_groups_with_signal`: share of problems where the group's attempts got different scores. GRPO learns nothing from a problem if every attempt scores the same, so if this stays low, the problems are too easy or too hard.
- `kl` (when `kl_coef > 0`) and `clip_frac`: if these grow fast, lower `lr`.

## Config notes

All settings are in `config.py`. For a Mac with 24 GB, `configs/mac_qwen05b.json` uses:
- LoRA with gradient checkpointing
- `micro_batch_size: 2`
- fp32

On CUDA the dtype defaults to bf16; raise `micro_batch_size` and `gen_batch_size` there.

## Known limitations

- **The sandbox is not a security boundary.** Model code can read your files and use the network. Use a container backend for untrusted models or long unattended runs.
- Generation uses plain `transformers`. On NVIDIA GPUs, vLLM would make rollouts several times faster.
- MBPP has two test problems with incorrect tests (`mbpp/180`, `mbpp/493`), so the eval ceiling is 99.6%.
