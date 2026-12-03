#!/usr/bin/env bash
# Plan 39 R33: r14d @89 on the 33-35 rad/s wheel. r14d's launcher settings (r14_chain.sh -> r9t_train.sh) with task
# Phase4-R33 (wheel_plant at the endpoint). Teachers calibrated on the old wheel are switched off so the first comparison
# isolates wheel adaptation (Codex round 2): the per-delay top teacher never fires (XT_R14_LO 99) and the per-delay
# mid-speed rows carry no copy (XT_R5_W 0, PPO there); anchor = r14d @89 (lambda 100) everywhere else.
#   bash scripts/rl_ownfast/r33_train.sh <run name> <iterations> <device> [smoke]
set -euo pipefail
cd ~/arpit-rl-ownfast
RN=${1:?run}; IT=${2:-120}; DEV=${3:-cuda:0}; NE=4096
[ "${4:-}" = smoke ] && { IT=3; NE=256; RN=${RN}_smoke; }
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed; R14D=$D/2026-12-02_00-02-06_r14d
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$R14D/model_89.pt
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R33 XT_R5_HI=6.0 XT_R14_JITS=0:$R14D/model_89_jit.pt \
  XT_R14_LO=99 XT_R14_FULL=99.5 XT_R14_W=0 XT_R14_CAP=0.15 XT_R14_HOLD_W=3.0 XT_R14_CAL= XT_R5_W=0 XT_SEED=${XT_SEED:-42}
exec bash scripts/rl_ownfast/r9t_train.sh $R14D/model_89.pt $RN $NE $IT $DEV
