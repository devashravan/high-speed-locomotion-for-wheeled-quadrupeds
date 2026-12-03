#!/usr/bin/env bash
# Plan 39 W1: one arm of the W33 stage (m22 @5342 on the 33-35 rad/s wheel), the way own-fast's train/run_stage.sh runs
# a stage: source the stage file, then a full resume (--resume_from) of m22 @5342.
#   XT_W33_ARM=a|b bash scripts/rl_ownfast/w33_train.sh <run name> <device> [smoke]
# smoke: 13 updates on 256 envs. Output: logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_<run name>/
set -euo pipefail
cd ~/arpit-rl-ownfast
export REPO=$PWD
RUN=${1:?run name}; DEV=${2:-cuda:0}
. scripts/rl_ownfast/w33.env
ITERS=$STAGE_ITERS; ENVS=$STAGE_NUM_ENVS
if [ "${3:-}" = smoke ]; then ITERS=13; ENVS=256; RUN=${RUN}_smoke; export XT_D2_UPDATES=13; fi
export XT_D2_RUN=$RUN
for f in "$STAGE_RESUME" "$XT_D2_TURN_JIT" ${XT_D2_P_JIT:+"$XT_D2_P_JIT"}; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
echo "w33 arm ${XT_W33_ARM:-a} run $RUN: task $STAGE_TASK, start $STAGE_RESUME, $ITERS updates, $ENVS envs, seed $STAGE_SEED, commit $(git rev-parse --short HEAD), teacher '${XT_D2_P_JIT}'"
exec ${PY:-$HOME/.conda/envs/dhav/bin/python} -u scripts/mjlab/train.py --task "$STAGE_TASK" --device "$DEV" \
  --num_envs "$ENVS" --num_steps_per_env "$STAGE_STEPS" --max_iterations "$ITERS" --seed "$STAGE_SEED" \
  --resume_from "$STAGE_RESUME" --run_name "$RUN" --logger tensorboard --headless
