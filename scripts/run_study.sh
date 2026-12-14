#!/bin/bash
# Seed replicates and GRPO ablations of configs/mac_qwen05b.json, run one after another.
# Safe to re-run: finished training runs and evaluations are skipped.
#
#   nohup caffeinate -is bash scripts/run_study.sh > runs/study.log 2>&1 &
#
# Each run takes about 3 hours on an M4 Pro, plus about 15 minutes to evaluate the final
# checkpoint on all 500 held-out problems (base-model results are in runs/mac_qwen05b/eval).
set -u
cd "$(dirname "$0")/.."
CAR=.venv/bin/car
BASE=configs/mac_qwen05b.json

# name | overrides (space-separated key=value)
RUNS=(
  "seed1|seed=1"
  "seed2|seed=2"
  "abl-ppo2|algo.ppo_epochs=2"
  "abl-logprob-temp|policy.logprob_temperature=0.8"
  "abl-drgrpo|algo.adv_norm=none algo.loss_agg=token_sum algo.loss_norm_tokens=384"
  "abl-turn-penalty|reward.kind=composite"
  # Follow-ups: does a KL penalty stop the two collapses, and is Dr. GRPO's result seed noise?
  "abl-ppo2-kl|algo.ppo_epochs=2 algo.kl_coef=0.04"
  "abl-turn-penalty-kl|reward.kind=composite algo.kl_coef=0.04"
  "abl-drgrpo-seed1|seed=1 algo.adv_norm=none algo.loss_agg=token_sum algo.loss_norm_tokens=384"
)

for entry in "${RUNS[@]}"; do
  name=${entry%%|*}
  overrides=${entry#*|}
  dir=runs/$name
  args=(--set "output_dir=$dir" --set save_every=0)
  for kv in $overrides; do args+=(--set "$kv"); done

  if [ ! -d "$dir/final" ]; then
    echo "$(date '+%F %T') train $name ($overrides)"
    if ! "$CAR" train --config "$BASE" "${args[@]}" --overwrite --ui plain; then
      echo "$(date '+%F %T') FAILED $name; continuing"
      continue
    fi
  fi
  if [ ! -f "$dir/eval/final.json" ]; then
    echo "$(date '+%F %T') eval $name"
    "$CAR" eval --run "$dir" || echo "$(date '+%F %T') eval FAILED $name"
  fi
done
echo "$(date '+%F %T') study done"
