#!/usr/bin/env bash
# Plan 43 screens (5 Dec 2026). For each "<run>:<ckpt list>" in $ARMS (checkpoint numbers in the run's own numbering):
# when the JIT appears, run_limits on delay / payload / stops / the 120 random robots (launch traces kept on the 0 and
# 20 ms delay cells). After the run's TRAIN_EXIT, on its newest checkpoint: run_limits on every robustness axis, the
# four-plant dashes (run_sim2real w_, wt_), the gate (flip), grass, multi-seed (obstacles, payload, mid band) and the
# slope battery (screen set). Labels <run>_<ckpt>. Log logs/r43_screen.log, marker R43_SCREENS_DONE.
#   ARMS="r43a_d1b199:100 r43b_d1b199:100 ..." bash scripts/rl_ownfast/r43_screen.sh [jobs per arm]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-8}; L=logs/r43_screen.log
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed
DEP=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_18-52-46_d1b/deploy.yaml
echo "r43 screen start $(date) commit $(git rev-parse --short HEAD) arms $ARMS" >> $L
run_arm() {
  local RN=$1 CKS=$2 R=""
  until R=$(ls -d $D/*_$RN 2>/dev/null | grep -v smoke | tail -1) && [ -n "$R" ]; do sleep 30; done
  for N in ${CKS//,/ }; do
    until [ -f $R/model_${N}_jit.pt ] || grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
    sleep 10
    [ -f $R/model_${N}_jit.pt ] || { echo "MISSING $RN $N" >> $L; continue; }
    cp $DEP $R/deploy.yaml
    $PY eval_critic/run_limits.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --groups lat,pl@,stop@,mc --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
  done
  until grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
  grep -q "TRAIN_EXIT 0" logs/$RN.log || { echo "TRAIN FAILED $RN" >> $L; return; }
  P=$(ls $R/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1/' | sort -n | tail -1)
  cp $DEP $R/deploy.yaml
  LB=${RN}_$P; P=$R/model_${P}_jit.pt
  $PY eval_critic/run_limits.py --policy $P --label $LB --groups lat,olat@,kp@,kd@,vnl@,legtq@,pl@,stop@,soft@,roll@,mu@,push@,uneven@,blocks@,step@,slope@,turn@,rand@,cmd@,mc --jobs $J >> $L 2>&1
  $PY eval_critic/run_sim2real.py --policy $P --label $LB --groups w_,wt_ --jobs $J >> $L 2>&1
  $PY eval_critic/run_gate.py --policy $P --label $LB --laws flip --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $P --label $LB --mid --jobs $J >> $L 2>&1
  $PY eval_critic/run_slope_battery.py --policy $P --label $LB --set screen --jobs $J >> $L 2>&1
  echo "final ${LB} done $(date)" >> $L
}
for A in $ARMS; do run_arm ${A%%:*} ${A#*:} & done
wait
echo "R43_SCREENS_DONE $(date)" >> $L
