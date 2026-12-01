#!/usr/bin/env bash
# Train one stage of the lineage with the exact environment it was trained with.
#   bash train/run_stage.sh <stage>            the stage (e.g. 53_m14: 310 PPO updates on 4096 envs, about 35 min on one RTX 4070 SUPER)
#   bash train/run_stage.sh <stage> smoke      13 updates on 256 envs (the check every original launch ran first)
# The stage file train/stages/<stage>.env holds every variable of the original training process; checkpoint paths
# point into checkpoints/. Output: logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_<run name>/ (scripts/mjlab/train.py).
# Optional:
#   PARENT=<checkpoint .pt>   start from your own parent instead of the shipped one (e.g. the output of your re-run of
#                             the previous stage). Every variable that pointed at the shipped parent (start checkpoint,
#                             and the hold target where it is the parent itself) is switched to it. Other inputs (teacher,
#                             turn hold, hold targets that are earlier stages) stay the shipped files.
#   PYTHON=<interpreter> (default: python), DEVICE=<torch device> (default: cuda:0).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
STAGE=${1:?usage: run_stage.sh <stage> [smoke]}
F="$REPO/train/stages/$STAGE.env"
[ -f "$F" ] || { echo "no stage file $F (stages with a stage file: $(ls "$REPO/train/stages" | sed 's/\.env//' | tr '\n' ' '))" >&2; exit 2; }
# shellcheck disable=SC1090
. "$F"
if [ -n "${PARENT:-}" ]; then
  P="$(cd "$(dirname "$PARENT")" && pwd)/$(basename "$PARENT")"
  [ -f "$P" ] || { echo "PARENT not found: $PARENT" >&2; exit 1; }
  for v in $(compgen -e); do [ "${!v}" = "$STAGE_RESUME" ] && export "$v=$P" && echo "  $v -> $P"; done
  STAGE_RESUME="$P"
fi
for v in XT_D2_P_JIT XT_D2_TURN_JIT XT_Y_ANCHOR XT_D2_ANCHOR; do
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
