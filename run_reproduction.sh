#!/bin/bash
# Reduced reproduction of Fig. 3 (noiseless preferences) of Knox et al., AAAI 2024.
# Reductions vs. the paper: MDPs 100-104 (5 instead of 30), preference set sizes 1000 and 3000
# (instead of 300..100000), deterministic (noiseless) preferences only, 3 seeds (SEED env var).
# Usage: bash run_reproduction.sh            (all 3 seeds, both conditions, 2 jobs in parallel)
set -u
export MDP_START=${MDP_START:-100}
export MDP_END=${MDP_END:-105}
export PREFS=${PREFS:-"1000,3000"}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p logs results
run_job() {
  seed=$1; cond=$2
  if [ "$cond" = "no_abs" ]; then FLAG="--dont_include_absorbing_transitions"; else FLAG=""; fi
  TAG="fig3_seed${seed}_${cond}"
  PREFIX="data/results/REPRO_${TAG}_"
  echo "[$(date +%T)] start $TAG"
  SEED=$seed python3 -m learn_advantage.advantage_learning_exp_handler --LR 2 --N_ITERS 1000 \
    --preference_assum pr --num_prefs "$PREFS" --start_MDP $MDP_START --end_MDP $MDP_END $FLAG \
    --output_dir_prefix "$PREFIX" --extra_details "$TAG" > logs/train_${TAG}.log 2>&1
  python3 -m learn_advantage.analysis.get_scaled_returns --checkpoints_of_interest 1000 \
    --preference_assum pr --num_prefs "$PREFS" --start_MDP $MDP_START --end_MDP $MDP_END $FLAG \
    --modes deterministic --output_dir_prefix "$PREFIX" --extra_details "$TAG" > logs/eval_${TAG}.log 2>&1
  echo "[$(date +%T)] done  $TAG (exit $?)"
}
export -f run_job
for s in $SEEDS; do for c in with_abs no_abs; do echo "$s $c"; done; done | xargs -P 2 -n 2 bash -c 'run_job "$0" "$1"'
echo "ALL DONE"
