# coding-agent-rl

A compact reinforcement-learning framework for training language models to write,
test and repair code. The model attempts a programming problem, its code is executed
against unit tests in a sandbox, failing test output is returned as feedback for another
attempt, and the policy is updated with GRPO from the resulting rewards.

The codebase is small (about 2,500 lines of Python) and runs end to end on a single Apple Silicon
laptop, a CPU, or an NVIDIA GPU.

<p align="center">
  <img src="docs/figures/heldout_solve_rate.png" width="420" alt="Held-out solve rate over training">
  <img src="docs/figures/baseline_comparison.png" width="420" alt="Base vs trained model on 500 held-out problems">
</p>

## Results

One training run of Qwen2.5-Coder-0.5B-Instruct with LoRA on MBPP (200 GRPO steps, seed 0,
about 3.5 hours on an M4 Pro with 24 GB of memory). The episode allows up to two attempts,
with test feedback in between.

| Evaluation | Metric | Base model | After training |
|---|---|---|---|
| Eval subset (first 100 MBPP test problems), tracked during training | solved within 2 attempts | 37% | 47% |
| | solved on first attempt | 37% | 43% |
| Full MBPP test split (500 problems) | solved within 2 attempts | 34.4% | 41.4% |
| | solved on first attempt | 33.4% | 38.6% |

All evaluations use greedy decoding and problems that are never trained on.

**How to read these numbers.** This is a single run with a single seed. The 37% to 47%
improvement on the 100-problem subset is an observed experimental result, not a
statistically established finding: the subset is small, and the curve was not monotonic
(it dipped to 33% at step 75). On the full 500-problem split, the trained checkpoint solves
58 problems the base model fails and fails 23 the base model solves (exact McNemar
p ≈ 1e-4). Repeating this evaluation reproduced the trained model's per-problem results
exactly and the base model's on 499 of 500 problems. That test shows these two models differ on this problem set. It says nothing
about how reliably the method improves a model across seeds, hyperparameters or
datasets, which would need repeated runs.

Reproduce with the commands under [Reproducing the reported run](#reproducing-the-reported-run).

## How it works

```mermaid
flowchart LR
    D[ProblemDataset] -->|batch of problems| C[RolloutCollector]
    C -->|batched generate| P[Policy<br/>HF model + LoRA]
    P -->|reply with code| E[CodingEnv]
    E -->|code + tests| S[Sandbox<br/>subprocess, rlimits]
    S -->|per-test results| E
    E -->|feedback, retry| P
    E -->|finished trajectories| R[RewardFn]
    R --> G[GRPO]
    G -->|LoRA update| P
    T[Trainer] -.-> C & G
    T -.-> L[metrics.jsonl<br/>samples.jsonl]
    L -.-> V[console, web app, figures]
```

**Environment.** An episode is one problem. In `write` mode the model sees the problem
statement (for MBPP, the description and one example assert); in `debug` and `repair`
modes it also sees buggy code to fix. The model replies with a fenced Python block. The
sandbox runs it with each `test_*` function in a fresh, isolated interpreter (`python -I`,
scrubbed environment, CPU, memory and file-size limits, a wall-clock timeout that kills the
process group, and a per-run nonce so the program cannot print fake results). If any test
fails and attempts remain, the traceback is appended to the conversation and the model
tries again.

**Reward.** By default the reward is the fraction of tests passed by the final attempt
(`test_pass_rate`). `binary` (all tests pass) and `composite` (pass rate minus a penalty per
extra attempt) are also available.

**GRPO.** For each problem the policy samples a group of $G$ episodes. Each episode's
advantage is its reward normalized within the group,

$$A_i = \frac{r_i - \operatorname{mean}(r_{1..G})}{\operatorname{std}(r_{1..G}) + \epsilon},$$

so no value network is needed, and groups where every episode got the same reward carry
no signal and are skipped. Every model turn of an episode is trained with that episode's
advantage using the PPO-clipped surrogate over completion tokens, averaged per sequence
and then over sequences:

$$\mathcal{L} = -\frac{1}{N}\sum_{i}\frac{1}{|y_i|}\sum_t \min\big(\rho_{i,t} A_i,\ \operatorname{clip}(\rho_{i,t}, 1\pm\varepsilon) A_i\big) + \beta\, \mathrm{KL}_{k3}(\pi_\theta \,\|\, \pi_{\text{ref}}).$$

The reference policy for the optional KL term is the base model with the LoRA adapter
disabled, so no second copy of the weights is kept in memory.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/damonphan/coding-agent-rl.git
cd coding-agent-rl
python3 -m venv .venv
.venv/bin/pip install -e '.[train,viz,dev]'
```

`train` installs PyTorch, transformers, peft and datasets. `viz` adds matplotlib for
figure export. The core package (configuration, sandbox, environment, web app) depends
only on `rich`.

## Quick start

```bash
.venv/bin/pytest                                         # unit and integration tests (~5 s)
.venv/bin/car train --config configs/debug.json          # full pipeline with a stub policy, no model
.venv/bin/car train --config configs/smoke_hf.json       # 3 real GRPO steps with Qwen 0.5B (~1 min)
```

## Web app

```bash
.venv/bin/car ui                                         # opens http://localhost:8765
```

One local site for the whole workflow:

- **New training run.** Pick a model (Qwen2.5-Coder presets or any Hugging Face causal LM), a
  problem set and the main hyperparameters, and start training.
- **Run pages.** Live progress and ETA, held-out accuracy against the base model, reward and
  learning-signal curves, the training log, and buttons to stop a run or evaluate it against
  the base model. An Episodes tab shows sampled attempts step by step: the problem, each
  attempt's code, test results and the feedback the agent received. A third tab lists
  checkpoints and the full config.
- **Compare runs.** Overlaid evaluation and training curves (smoothing adjustable, hover for
  values, SVG export), base-vs-trained results, checkpoint scores and a hyperparameter diff.

Runs are ordinary `car train` and `car eval` processes, so they keep going if the page is
closed, and runs started from the command line show up too. The server listens on localhost
only and runs one job at a time.

`car dashboard -o runs/site.html` exports the same site as a single read-only HTML file, with
the run data embedded, for sharing without a server.

## Training

```bash
.venv/bin/python scripts/prepare_mbpp.py                 # writes data/mbpp_{train,test}.jsonl
.venv/bin/car train --config configs/mac_qwen05b.json
```

More training data: `scripts/prepare_apps.py` adds 1,376 introductory problems from APPS
(MIT licence) in the same format, written to `data/apps_train.jsonl` and, combined with
MBPP-train, `data/mbpp_apps_train.jsonl` (1,850 problems). A problem is kept only if one of
its reference solutions passes the generated tests in the sandbox, and problems sharing a
function name or an 8-word phrase with any MBPP test problem are dropped. Evaluation stays
on MBPP-test, so results remain comparable.

| Config | Purpose |
|---|---|
| `configs/debug.json` | Stub policy on three toy problems; checks the pipeline in seconds |
| `configs/smoke_hf.json` | Real model, three steps on the toy problems |
| `configs/mac_qwen05b.json` | The reported run: Qwen2.5-Coder-0.5B, MBPP, 200 steps |
| `configs/mac_qwen05b_quick.json` | 60 steps, single attempt, for faster iteration |
| `configs/mac_qwen05b_mix.json` | 400 steps on MBPP-train + APPS (run `prepare_apps.py` first) |

Any setting can be overridden from the command line, and every config is validated before
training starts:

```bash
.venv/bin/car train --config configs/mac_qwen05b.json --set algo.lr=1e-5 --set output_dir=runs/lr1e-5
```

On an interactive terminal, training shows a live dashboard with progress, ETA, rolling
training metrics with sparklines, held-out accuracy against the baseline, throughput,
memory and the latest checkpoint. Use `--ui plain` for one line per step (the default when
output is redirected), or `--ui none`. A run directory that already holds a run is never
overwritten unless you pass `--overwrite`.

Each run writes to `runs/<name>/`:

| File | Contents |
|---|---|
| `config.json` | The resolved configuration |
| `metrics.jsonl` | One row per step: reward, solve rates, advantage statistics, loss, gradient norm, timings, memory; plus evaluation rows. This is the source of truth; the console and web app only read it. |
| `samples.jsonl` | One full trajectory per step (code, test results, feedback), for inspecting what the model writes |
| `checkpoint-N/`, `final/` | LoRA adapters |

Steps where no group has reward variance are recorded with `"skipped": true` and a
`skip_reason` instead of a loss value.

## Evaluation

```bash
.venv/bin/car eval --run runs/mac_qwen05b --checkpoint final --baseline
```

This evaluates a checkpoint on the run's full held-out set and, with `--baseline`,
evaluates the base model on the same problems with the adapter disabled. It writes
per-problem results and a paired comparison (problems gained and lost, exact McNemar
p-value) to `runs/<name>/eval/<checkpoint>.json`. Use `--limit N` for a quick check on the
first N problems.

## Figures

```bash
.venv/bin/car plot runs/mac_qwen05b -o figures           # PDF and PNG figures
```

`car plot` writes matplotlib figures sized for a paper column.

## Reproducing the reported run

```bash
.venv/bin/python scripts/prepare_mbpp.py
.venv/bin/car train --config configs/mac_qwen05b.json
.venv/bin/car eval --run runs/mac_qwen05b --baseline
```

Python, NumPy and PyTorch are seeded from the config's `seed`, and the problem sampler has
its own seeded generator. Sampling on MPS and some CUDA kernels is not bitwise
deterministic, so a rerun follows a similar but not identical trajectory. Greedy
evaluation of a fixed checkpoint is repeatable. The reported run used torch 2.15,
transformers 5.27 and peft 0.22 on macOS with an M4 Pro.

## Repository layout

```
src/coding_agent_rl/
  config.py          dataclass configs, validation, CLI overrides
  data.py            Problem schema, JSONL loading, seeded sampler
  sandbox.py         subprocess execution with resource limits
  env.py             multi-turn episodes and trajectories
  rewards.py         reward functions
  rollout.py         batched rollout collection
  policies/          HF transformers + LoRA policy; stub policy for tests
  algorithms/        GRPO
  evaluation.py      held-out evaluation, paired comparison
  trainer.py         training loop
  tracking/          JSONL logging and the live console
  runs.py            reads run directories (shared by the web app and plots)
  plotting.py        publication figures
  webapp/            local web app: launch, monitor, browse episodes, compare
  cli.py             `car train | eval | dashboard | plot | ui`
configs/             experiment configs
scripts/             dataset preparation
tests/unit, tests/integration
```

## Development

```bash
.venv/bin/pytest                    # fast tests
.venv/bin/pytest -m slow            # also trains two steps with the real model
.venv/bin/ruff check src tests scripts && .venv/bin/ruff format src tests scripts
```

The repository includes VS Code settings that hide caches, virtual environments and large
generated files, format with Ruff on save, run type checking with Pylance, and provide
launch configurations and tasks for training, evaluation, tests and the web app.

## Known limitations

- **Evidence.** Results come from one seed, one small model and one benchmark. MBPP is
  public and may overlap with the model's pretraining data; that inflates absolute scores
  but affects the base and trained models alike.
- **Sandbox isolation.** The subprocess sandbox limits resources but is not a security
  boundary: generated code can read files and reach the network. Use a container backend
  for untrusted models or unattended runs.
- **Partial-credit reward.** The default reward gives credit for each passing test, and
  the MBPP prompt shows one of the graded asserts, so hardcoding that example earns
  partial reward. Spot checks of the reported run's logged samples found genuine partial
  solutions rather than hardcoded outputs, but only one episode per step is logged, so this
  is not a systematic audit. `binary` is the safer choice for longer runs.
- **Credit assignment across turns.** Every turn of an episode receives the episode's
  advantage, so a wrong first attempt followed by a successful repair is reinforced as a
  whole. With `test_pass_rate`, solving on the first or the second attempt earns the same
  reward.
- **On-policy setting.** With `ppo_epochs = 1` (the reported configuration) the probability
  ratio is identically 1, so clipping never activates and the update is a group-baseline
  policy gradient. Log-probabilities are computed at temperature 1 while rollouts are
  sampled at the configured temperature (0.8 in the reported run), a small mismatch
  between the sampling and optimized distributions.
- **Token accounting.** Completions are decoded to text and re-tokenized for training, with
  an end-of-sequence token appended, including for completions cut off at
  `max_new_tokens`, which never emitted one.
- **Loss normalization.** Per-sequence token averaging weights tokens of short completions
  more than those of long ones, and dividing advantages by the group standard deviation
  up-weights groups with low reward variance; both are known biases of standard GRPO.
- **Throughput.** Generation uses plain `transformers`; vLLM or another batched inference
  server would make rollouts several times faster on GPUs.

## Roadmap

- Repeat the reported configuration over several seeds and report the spread.
- Ablations: binary versus partial-credit reward, single versus multi-turn episodes, turn
  penalties, group size.
- Evaluation on HumanEval+ and MBPP+ for stricter tests, and on LiveCodeBench to limit
  contamination.
- Debug and repair datasets with injected bugs, and per-turn credit assignment.
- Container-based sandbox and vLLM-backed generation for larger models.

## License

MIT. See [LICENSE](LICENSE).
