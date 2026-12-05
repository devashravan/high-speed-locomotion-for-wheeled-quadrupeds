#!/usr/bin/env bash
# Plan 46 (5 Dec 2026; plans/rl_ownfast/46_plan.md, Codex-reviewed): reach high speed sooner from d1b @199, keeping its
# tracking and without degrading its launch dip / crouch. d1b's launcher chain on Phase4-R43; warm start + anchor d1b @199
# (lambda 100); r14 top rows weight 3 (base label); obstacle / loaded-stop hold 3; mid-band hold weight 3 (identity
# calibration, teacher = d1b @199); LR 2e-5; 300 updates.
# Acceleration window: straight command >= 5 m/s, vx < 0.95 x command. In it: thigh / calf copy x0 (ramp 20 updates,
# held 0.2 s past the window), pitch no-regress hinge (standing pitch + 3.3 deg = d1b's dip, weight 4, cap 2 deg), crouch
# no-regress hinge (base below 0.40 m above the tile = d1b's launch minimum, flat tiles, weight 4). Launch cohort: 60 % of dashes stand 2 s then step to
# U(5.5, 7.2), 40 % step from the reset; dash share on flat 0.30.
#   F1 = acceleration reward (clip(vx / cmd, 0, 1) in the window) weight 1
#   F2 = the same, weight 2
#   F3 = F1 + wheel-spin guard (rim speed > 1.25 x body speed in the window), weight 1
#   F4 = mid-band hold weight 3 only (control: no launch changes)
#   bash scripts/rl_ownfast/r46_train.sh <F1|F2|F3|F4> <device> [iterations] [smoke]
set -euo pipefail
cd ~/arpit-rl-ownfast
ARM=${1:?arm}; DEV=${2:-cuda:0}; IT=${3:-300}; NE=4096; CK=199
RN=r46${ARM,,}_d1b${CK}
[ "${4:-}" = smoke ] && { IT=3; NE=256; RN=${RN}_smoke; }
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$D/2026-12-04_18-52-46_d1b
for f in $B/model_${CK}.pt $B/model_${CK}_jit.pt scripts/rl_ownfast/cal_identity.json; do [ -f $f ] || { echo "missing $f" >&2; exit 1; }; done
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 XT_R9_ANCHOR=$B/model_${CK}.pt
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R43 XT_R14_JITS=0:$B/model_${CK}_jit.pt \
  XT_R14_LO=6.0 XT_R14_FULL=6.5 XT_R14_W=3.0 XT_R14_CAP=0.15 XT_R14_HOLD_W=3.0 XT_R14_CAL= XT_SEED=${XT_SEED:-42} XT_R43_RUN=$RN
export XT_R5_MID_JIT=$B/model_${CK}_jit.pt XT_R5_CAL=$PWD/scripts/rl_ownfast/cal_identity.json XT_R5_LO=2.75 XT_R5_HI=6.0 XT_R5_W=3.0
unset XT_R43_DR XT_R43_LAUNCH_W XT_R43_ROLL XT_R43_DR_BCW XT_R43_LOAD_BCW XT_R43_LAUNCH_BCW XT_R43_LAUNCH_COHORT XT_R43_STD_TK \
  XT_R43_ACC_W XT_R43_CROUCH_W XT_R43_SLIP_W
if [ "$ARM" != F4 ]; then
  export XT_R43_LAUNCH_COHORT=1 XT_R43_LAUNCH_PROBS=0.4,0.0,0.6 XT_R43_LAUNCH_HOLD=1.5 XT_R43_DASH_RANGE=5.5,7.2 XT_R43_DASH_FLAT=0.30
  export XT_R43_LAUNCH_CMIN=5.0 XT_R43_LAUNCH_FRAC=0.95 \
    XT_R43_LAUNCH_W=4.0 XT_R43_LAUNCH_THR=3.3 XT_R43_LAUNCH_RAMP=30 XT_R43_LAUNCH_CAP=1.0 \
    XT_R43_LAUNCH_BCW=0.0 XT_R43_LAUNCH_BCW_RAMP=20 XT_R43_CROUCH_W=4.0 XT_R43_CROUCH_H=0.40
  case $ARM in F1|F3) export XT_R43_ACC_W=1.0;; F2) export XT_R43_ACC_W=2.0;; esac
  [ "$ARM" = F3 ] && export XT_R43_SLIP_W=1.0
fi
exec bash scripts/rl_ownfast/r9t_train.sh $B/model_${CK}.pt $RN $NE $IT $DEV -- --learning_rate 2e-5
