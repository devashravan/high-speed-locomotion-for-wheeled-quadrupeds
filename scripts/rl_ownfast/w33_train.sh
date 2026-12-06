#!/usr/bin/env bash
# Plan 39 W1: one arm of the W33 stage (m22 @5342 on the 33-35 rad/s wheel), the way own-fast's train/run_stage.sh runs
# a stage: source the stage file, then a full resume (--resume_from) of m22 @5342.
#   XT_W33_ARM=a|b bash scripts/rl_ownfast/w33_train.sh <run name> <device> [smoke]
# smoke: 13 updates on 256 envs.
# Continue a stopped arm: W33_FROM=<model_N.pt> W33_DONE=<updates it had done>. It runs the remaining updates, with
# the wheel ramp and the update-counted copy/teacher schedules offset by W33_DONE.
# Output: logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_<run name>/
set -euo pipefail
cd ~/arpit-rl-ownfast
export REPO=$PWD
RUN=${1:?run name}; DEV=${2:-cuda:0}
. scripts/rl_ownfast/w33.env
ITERS=$STAGE_ITERS; ENVS=$STAGE_NUM_ENVS
if [ -n "${W33_FROM:-}" ]; then
  STAGE_RESUME=$W33_FROM; ITERS=$((STAGE_ITERS - ${W33_DONE:?W33_DONE}))
  export XT_W33_RAMP_DONE=$W33_DONE XT_UPDATES_DONE0=$W33_DONE
fi
if [ "${3:-}" = smoke ]; then ITERS=13; ENVS=256; RUN=${RUN}_smoke; export XT_D2_UPDATES=13; fi
export XT_D2_RUN=$RUN
# XT_NO_EXPANDABLE=1: plain CUDA allocator. Expandable segments call NVML, which fails while the server's NVIDIA
# kernel driver and user library versions differ (4 Dec 2026: 580.178 vs 580.196, until a reboot).
[ "${XT_NO_EXPANDABLE:-0}" = 1 ] && unset PYTORCH_CUDA_ALLOC_CONF
for f in "$STAGE_RESUME" "$XT_D2_TURN_JIT" ${XT_D2_P_JIT:+"$XT_D2_P_JIT"}; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done
echo "resolved: lambda XT_Y_BC=${XT_Y_BC} broad cut XT_W33_BCW=${XT_W33_BCW} jitter cut XT_B4_JIT_BCW=${XT_B4_JIT_BCW} teacher cx ${XT_D2_P_CX} cw ${XT_D2_P_CW} w ${XT_D2_P_W} ramp ${XT_D2_P_RAMP} flat ${XT_D2_E_FLAT} flat_loaded ${XT_W33_FLAT_LOADED:-0} lr ${XT_D2_LR} lags ${XT_B_LAGS}@${XT_B_LAGP}"
echo "w33 arm ${XT_W33_ARM:-a} run $RUN (done before: ${W33_DONE:-0}): task $STAGE_TASK, start $STAGE_RESUME, $ITERS updates, $ENVS envs, seed $STAGE_SEED, commit $(git rev-parse --short HEAD), teacher '${XT_D2_P_JIT}'"
exec ${PY:-$HOME/.conda/envs/dhav/bin/python} -u scripts/mjlab/train.py --task "$STAGE_TASK" --device "$DEV" \
  --num_envs "$ENVS" --num_steps_per_env "$STAGE_STEPS" --max_iterations "$ITERS" --seed "$STAGE_SEED" \
  --resume_from "$STAGE_RESUME" --run_name "$RUN" --logger tensorboard --headless
