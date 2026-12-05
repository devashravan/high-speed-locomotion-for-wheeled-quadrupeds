#!/usr/bin/env bash
# Plan 44 (5 Dec 2026; plans/rl_ownfast/44_plan.md, Codex-reviewed): the plan-43 follow-up on d1b @199, 400 updates,
# LR 2e-5, d1b's launcher chain on task Phase4-R43, warm start + anchor d1b @199 (lambda 100), r14 top rows weight 3 with
# the base as label, obstacle / loaded-stop hold 3, mid-band hold (r5 rows 2.75-6 m/s, teacher = d1b @199, identity
# calibration, weight 1).
#   E1 = launch package: stand-then-step dash cohort (60 % of dashes stand 2 s then step to U(5.5, 7.2); dash share on
#        flat 0.30) + launch hinge (weight 2, standing pitch + 0.75 deg, cap 2 deg) + launch-row copy x0 on thigh / calf
#        (ramp 20 updates, mask held 0.2 s) + mid-band hold
#   E2 = E1 + plan 43 C's package (leg_motor_dr 70 %, copy x0.1 on randomised and loaded sprint rows, delay 0-25 ms)
#   E3 = E2 + thigh / calf action std x1.3 (Codex: isolate the std change in one arm)
#   E4 = mid-band hold only (control for the tracking fix)
#   bash scripts/rl_ownfast/r44_train.sh <E1|E2|E3|E4> <device> [iterations] [smoke]
set -euo pipefail
cd ~/arpit-rl-ownfast
ARM=${1:?arm}; DEV=${2:-cuda:0}; IT=${3:-400}; NE=4096; CK=199
RN=r44${ARM,,}_d1b${CK}
[ "${4:-}" = smoke ] && { IT=3; NE=256; RN=${RN}_smoke; }
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$D/2026-12-04_18-52-46_d1b
for f in $B/model_${CK}.pt $B/model_${CK}_jit.pt scripts/rl_ownfast/cal_identity.json; do [ -f $f ] || { echo "missing $f" >&2; exit 1; }; done
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 XT_R9_ANCHOR=$B/model_${CK}.pt
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R43 XT_R14_JITS=0:$B/model_${CK}_jit.pt \
  XT_R14_LO=6.0 XT_R14_FULL=6.5 XT_R14_W=3.0 XT_R14_CAP=0.15 XT_R14_HOLD_W=3.0 XT_R14_CAL= XT_SEED=${XT_SEED:-42} XT_R43_RUN=$RN
# mid-band hold: r5 rows with the base itself as teacher (identity calibration) at weight 1 (d1b / plan 43 had 0)
export XT_R5_MID_JIT=$B/model_${CK}_jit.pt XT_R5_CAL=$PWD/scripts/rl_ownfast/cal_identity.json XT_R5_LO=2.75 XT_R5_HI=6.0 XT_R5_W=1.0
unset XT_R43_DR XT_R43_LAUNCH_W XT_R43_ROLL XT_R43_DR_BCW XT_R43_LOAD_BCW XT_R43_LAUNCH_BCW XT_R43_LAUNCH_COHORT XT_R43_STD_TK
if [ "$ARM" != E4 ]; then
  export XT_R43_LAUNCH_COHORT=1 XT_R43_LAUNCH_PROBS=0.4,0.0,0.6 XT_R43_LAUNCH_HOLD=1.5 XT_R43_DASH_RANGE=5.5,7.2 XT_R43_DASH_FLAT=0.30
  export XT_R43_LAUNCH_W=2.0 XT_R43_LAUNCH_THR=0.75 XT_R43_LAUNCH_RAMP=30 XT_R43_LAUNCH_CAP=1.0 \
    XT_R43_LAUNCH_BCW=0.0 XT_R43_LAUNCH_BCW_RAMP=20
fi
if [ "$ARM" = E2 ] || [ "$ARM" = E3 ]; then
  export XT_R43_DR=1 XT_R43_FRAC=0.7 XT_R43_KP=0.75,1.2 XT_R43_KD=0.7,1.3 XT_R43_SPREAD=0.05 \
    XT_R43_SAG_FRAC=0.45 XT_R43_SAG=0.85,0.95 XT_R43_DEEP_FRAC=0.05 XT_R43_DEEP=0.7,0.8 XT_R43_TQ_FRAC=0.25 XT_R43_TQ=0.8,1.0 \
    XT_R43_DR_BCW=0.1 XT_R43_LOAD_BCW=0.1
  export XT_B_LAGS=0,2,3,4,5 XT_B_LAGP=0.2,0.15,0.25,0.3,0.1 XT_R14_LAGS=0,2,3,4,5
fi
[ "$ARM" = E3 ] && export XT_R43_STD_TK=1.3
# continue after an interruption (server reboot 5 Dec 15:55): R44_FROM=<model_N.pt of this arm> R44_DONE=<N>. Warm start
# from that checkpoint (fresh optimizer; the launch ramps re-run), anchor and teachers stay d1b @199, the remaining
# updates only, run name suffix _c. E3's checkpoint already carries the x1.3 std, so it is not applied again.
BASEPT=$B/model_${CK}.pt
if [ -n "${R44_FROM:-}" ]; then
  BASEPT=$R44_FROM; IT=$((IT - ${R44_DONE:?R44_DONE})); RN=${RN}_c; export XT_R43_RUN=$RN; unset XT_R43_STD_TK
fi
exec bash scripts/rl_ownfast/r9t_train.sh $BASEPT $RN $NE $IT $DEV -- --learning_rate 2e-5
