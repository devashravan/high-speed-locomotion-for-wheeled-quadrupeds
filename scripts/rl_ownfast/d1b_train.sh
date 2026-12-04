#!/usr/bin/env bash
# Plan 40 stage 1 pilot B (agreed with Claude + Codex, 4 Dec 2026): R33 @119 (r14d on the 33-35 rad/s wheel) learns m36's
# 0 ms sprint. R33's launcher (r33_train.sh -> r9t_train.sh, task Phase4-R33, anchor = the base, lambda 100) with the r14
# per-delay top-speed teacher switched on for lag 0 only: m36 @6797's labels on clean straight settled rows at command
# >= 6.0 (blended in to 6.5), row weight 3. Every other delay has no teacher and keeps the anchor (R33) label. The mid
# band keeps no copy (XT_R5_W 0, PPO), as in R33. Delay mix 0/10/15/20/30 ms at 25/15/20/25/15 % (r9t default).
#   bash scripts/rl_ownfast/d1b_train.sh <run name> <iterations> <device> [smoke]
set -euo pipefail
cd ~/arpit-rl-ownfast
RN=${1:?run}; IT=${2:-200}; DEV=${3:-cuda:0}; NE=4096
[ "${4:-}" = smoke ] && { IT=3; NE=256; RN=${RN}_smoke; }
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R33=$HOME/arpit-rl-ownfast/runs/r33_119; M36=$HOME/arpit-rl-ownfast/runs/m36_6797
for f in $R33/model_119.pt $R33/model_119_jit.pt $M36/model_6797_jit.pt; do [ -f $f ] || { echo "missing $f" >&2; exit 1; }; done
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$R33/model_119.pt
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R33 XT_R5_HI=6.0 XT_R14_JITS=0:$M36/model_6797_jit.pt \
  XT_R14_LO=6.0 XT_R14_FULL=6.5 XT_R14_W=3.0 XT_R14_CAP=0.15 XT_R14_HOLD_W=3.0 XT_R14_CAL= XT_R5_W=0 XT_SEED=${XT_SEED:-42}
exec bash scripts/rl_ownfast/r9t_train.sh $R33/model_119.pt $RN $NE $IT $DEV
