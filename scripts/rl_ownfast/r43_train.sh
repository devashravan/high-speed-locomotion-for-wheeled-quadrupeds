#!/usr/bin/env bash
# Plan 43 (5 Dec 2026; Claude + Codex, plans/rl_ownfast/43_*.md): next stage on a d1b checkpoint, d1b's launcher chain
# (r9t_train.sh, R14 trainer) on task Phase4-R43 (= Phase4-R33 + the XT_R43_* options), warm start from the d1b
# checkpoint, anchor = that checkpoint (lambda 100), LR 1e-5, the r14 top rows kept at weight 3 with the base itself as
# their label (XT_R14_JITS 0:<base jit>), obstacle / loaded-stop hold 3.
#   A = continuation control (d1b's delay mix)
#   B = A + launch nose-down hinge (weight 1, standing pitch + 0.75 deg, ramp 30 updates)
#   C = B + leg_motor_dr (70 %: kp x0.75-1.2, kd x0.7-1.3, sag x0.85-0.95 on 45 %, deep sag x0.7-0.8 on 5 %, leg torque
#       x0.8-1.0 on 25 %) with copy x0.1 on randomised sprint rows and on loaded sprint rows; delay 0-25 ms (owner scope:
#       hardware <= 15-16 ms, 20 ms margin)
#   D = C + football-field rolling resistance (20 % of robots, wheel rolling friction U(0.012, 0.020))
#   bash scripts/rl_ownfast/r43_train.sh <A|B|C|D> <d1b checkpoint number> <device> [iterations] [smoke]
set -euo pipefail
cd ~/arpit-rl-ownfast
ARM=${1:?arm}; CK=${2:?d1b checkpoint}; DEV=${3:-cuda:0}; IT=${4:-200}; NE=4096
RN=r43${ARM,,}_d1b${CK}
[ "${5:-}" = smoke ] && { IT=3; NE=256; RN=${RN}_smoke; }
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$D/2026-12-04_18-52-46_d1b
for f in $B/model_${CK}.pt $B/model_${CK}_jit.pt; do [ -f $f ] || { echo "missing $f" >&2; exit 1; }; done
export PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R4_SPRINT_JIT=unused-r14 \
  XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R9_ANCHOR=$B/model_${CK}.pt
export XT_TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R43 XT_R5_HI=6.0 XT_R14_JITS=0:$B/model_${CK}_jit.pt \
  XT_R14_LO=6.0 XT_R14_FULL=6.5 XT_R14_W=3.0 XT_R14_CAP=0.15 XT_R14_HOLD_W=3.0 XT_R14_CAL= XT_R5_W=0 XT_SEED=${XT_SEED:-42} \
  XT_R43_RUN=$RN
unset XT_R43_DR XT_R43_LAUNCH_W XT_R43_ROLL XT_R43_DR_BCW XT_R43_LOAD_BCW
if [ "$ARM" != A ]; then export XT_R43_LAUNCH_W=1.0 XT_R43_LAUNCH_THR=0.75 XT_R43_LAUNCH_RAMP=30; fi
if [ "$ARM" = C ] || [ "$ARM" = D ]; then
  export XT_R43_DR=1 XT_R43_FRAC=0.7 XT_R43_KP=0.75,1.2 XT_R43_KD=0.7,1.3 XT_R43_SPREAD=0.05 \
    XT_R43_SAG_FRAC=0.45 XT_R43_SAG=0.85,0.95 XT_R43_DEEP_FRAC=0.05 XT_R43_DEEP=0.7,0.8 XT_R43_TQ_FRAC=0.25 XT_R43_TQ=0.8,1.0 \
    XT_R43_DR_BCW=0.1 XT_R43_LOAD_BCW=0.1
  export XT_B_LAGS=0,2,3,4,5 XT_B_LAGP=0.2,0.15,0.25,0.3,0.1 XT_R14_LAGS=0,2,3,4,5
fi
[ "$ARM" = D ] && export XT_R43_ROLL=0.2,0.012,0.020
# round 2 (06:58): the anchor copy held d1b's launch dip in round 1. R2_LAUNCH_BCW (default 1 = round 1) scales the
# copy on launch-window rows; R2_LAUNCH_W overrides the hinge weight. The run name gets the suffix R2_TAG.
[ -n "${R2_LAUNCH_BCW:-}" ] && export XT_R43_LAUNCH_BCW=$R2_LAUNCH_BCW
[ -n "${R2_LAUNCH_W:-}" ] && export XT_R43_LAUNCH_W=$R2_LAUNCH_W
# Codex round 2: thigh / calf only, minimum not product, ramp over 20 updates, mask held 0.2 s, hinge capped at 2 deg
[ -n "${R2_LAUNCH_BCW:-}" ] && export XT_R43_LAUNCH_BCW_RAMP=20 XT_R43_LAUNCH_CAP=1.0
[ -n "${R2_TAG:-}" ] && { RN=${RN}${R2_TAG}; export XT_R43_RUN=$RN; }
exec bash scripts/rl_ownfast/r9t_train.sh $B/model_${CK}.pt $RN $NE $IT $DEV -- --learning_rate 1e-5
