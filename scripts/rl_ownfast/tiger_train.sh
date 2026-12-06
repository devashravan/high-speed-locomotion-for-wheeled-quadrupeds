#!/usr/bin/env bash
# Tiger (6 Dec 2026): m36b @6997 + the corner-payload fix, on the plan 41 / 42 route. Task Phase4-Tiger
# (phase4_tiger_env_cfg.py) = Phase4-W33 (m22's task and copy loss) + side / corner loads 10-15 kg, pushes aimed at the
# loaded side, level-under-load and yaw-steady costs, copy weight x XT_TG_BCW on side-loaded / just-pushed loaded rows.
# Base settings = plan 41 arm e0 (full resume of m36b, copy rows anchored to m36b itself, wheel at the 33-35 endpoint,
# 15 % hedge, LR 1e-5) with plan 42 f2's two fixes (no broad copy cut above 3 m/s; delay 0 / 10 / 15 / 20 ms).
#   bash scripts/rl_ownfast/tiger_train.sh [run name] [device] [smoke]
#   ITERS=500 NUM_ENVS=4096 bash scripts/rl_ownfast/tiger_train.sh tiger cuda:0
# smoke: 3 updates on 64 envs. Output: logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_<run name>/
set -euo pipefail
cd "$(dirname "$0")/../.."
export REPO=$PWD
RUN=${1:-tiger}; DEV=${2:-cuda:0}
export XT_W33_ARM=e0
. scripts/rl_ownfast/w33.env
STAGE_TASK="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Tiger"
ITERS=${ITERS:-500}; ENVS=${NUM_ENVS:-4096}
# plan 42 f2 fixes
export XT_W33_CX="0" XT_B_LAGS="0,2,3,4" XT_B_LAGP="0.22,0.18,0.28,0.32" XT_B4_JIT_FRAC="0.2" XT_B4_JIT_MAX="4"
# Tiger
export XT_TG_PAY="${XT_TG_PAY:-0.45}" XT_TG_KGS="${XT_TG_KGS:-10,12.5,15}" XT_TG_PUSH_LOAD="${XT_TG_PUSH_LOAD:-0.5}"
export XT_TG_SPREAD="${XT_TG_SPREAD:-35}" XT_TG_CD="${XT_TG_CD:-0.6}" XT_TG_LEVEL_W="${XT_TG_LEVEL_W:-2.0}"
export XT_TG_YAW_W="${XT_TG_YAW_W:-0.5}" XT_TG_Y_MIN="${XT_TG_Y_MIN:-0.02}" XT_TG_PUSH_S="${XT_TG_PUSH_S:-2.0}"
export XT_TG_BCW="${XT_TG_BCW:-0.1}"
if [ "${3:-}" = smoke ]; then ITERS=3; ENVS=64; RUN=${RUN}_smoke; fi
export XT_D2_ITERS="$ITERS" XT_D2_UPDATES="$ITERS" XT_D2_SAVE="${SAVE_EVERY:-50}" XT_D2_RUN="$RUN"
[ "${XT_NO_EXPANDABLE:-0}" = 1 ] && unset PYTORCH_CUDA_ALLOC_CONF
unset MUJOCO_GL PYOPENGL_PLATFORM            # headless training renders nothing; EGL is not always present under WSL
case "$DEV" in cpu) unset PYTORCH_CUDA_ALLOC_CONF;; esac
for f in "$STAGE_RESUME" "$XT_D2_TURN_JIT"; do [ -f "$f" ] || { echo "missing $f (copy m36b_6997 into runs/m36b_6997/)" >&2; exit 1; }; done
echo "tiger run $RUN: task $STAGE_TASK, start / anchor $STAGE_RESUME, $ITERS updates, $ENVS envs, seed $STAGE_SEED, LR $XT_B_LR, copy x$XT_TG_BCW on side-loaded rows"
exec ${PY:-python} -u scripts/mjlab/train.py --task "$STAGE_TASK" --device "$DEV" \
  --num_envs "$ENVS" --num_steps_per_env "$STAGE_STEPS" --max_iterations "$ITERS" --seed "$STAGE_SEED" \
  --resume_from "$STAGE_RESUME" --run_name "$RUN" --logger tensorboard --headless
