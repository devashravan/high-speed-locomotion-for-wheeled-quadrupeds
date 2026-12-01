#!/usr/bin/env bash
# Train one stage of the lineage with the exact environment it was trained with.
#   bash train/run_stage.sh <stage>            full stage (e.g. 53_m14: 310 PPO updates on 4096 envs, about 35 min on one RTX 4070 SUPER)
#   bash train/run_stage.sh <stage> smoke      13 updates on 256 envs (the check every original launch ran first)
# The stage file train/stages/<stage>.env holds every variable of the original training process; checkpoint paths
# point into checkpoints/. Output: logs/rsl_rl/... as written by scripts/mjlab/train.py (folder name ends in the run name).
# Optional: PYTHON=<interpreter> (default: python), DEVICE=<torch device> (default: cuda:0).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
STAGE=${1:?usage: run_stage.sh <stage> [smoke]}
F="$REPO/train/stages/$STAGE.env"
[ -f "$F" ] || { echo "no stage file $F" >&2; exit 2; }
# shellcheck disable=SC1090
. "$F"
for v in XT_D2_P_JIT XT_D2_TURN_JIT XT_Y_ANCHOR; do
  p="${!v:-}"; [ -z "$p" ] || [ -f "$p" ] || { echo "missing input $v=$p" >&2; exit 1; }
done
[ -f "$STAGE_RESUME" ] || { echo "missing start checkpoint $STAGE_RESUME" >&2; exit 1; }
ITERS=$STAGE_ITERS; ENVS=$STAGE_NUM_ENVS; RUN=$STAGE_RUN_NAME
if [ "${2:-}" = smoke ]; then
  ITERS=13; ENVS=256; RUN="${STAGE_RUN_NAME}_smoke"; export XT_D2_UPDATES=13
  [ -n "${XT_D2_RUN:-}" ] && unset XT_D2_RUN
fi
if [ "$(uname -s | cut -c1-5)" != Linux ]; then unset MUJOCO_GL PYOPENGL_PLATFORM; fi   # EGL is Linux-only; training is headless
cd "$REPO"
echo "stage $STAGE: task $STAGE_TASK, start $STAGE_RESUME, $ITERS updates, $ENVS envs, seed $STAGE_SEED, run $RUN"
exec "${PYTHON:-python}" -u scripts/mjlab/train.py --task "$STAGE_TASK" --device "${DEVICE:-cuda:0}" \
  --num_envs "$ENVS" --num_steps_per_env "$STAGE_STEPS" --max_iterations "$ITERS" --seed "$STAGE_SEED" \
  --resume_from "$STAGE_RESUME" --run_name "$RUN" --logger tensorboard --headless
