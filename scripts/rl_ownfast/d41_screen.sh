#!/usr/bin/env bash
# Plan 41 screens (5 Dec 2026). For each "<run>:<ckpt list>" in $ARMS (checkpoint numbers in the run's own numbering),
# when the checkpoint's JIT appears: run_limits.py on the robustness axes (delay, kp, kd, supply sag, leg torque) and
# the 120-robot Monte Carlo. After the run's TRAIN_EXIT, on its newest checkpoint: the same, plus the four-plant dashes
# (run_sim2real w_, wt_). Metrics-only where the runners allow (disk quota). Everything stays in this repo.
#   ARMS="e0:7050,7100,7150 e1:7050,7100,7150 e2:7050,7100,7150" bash scripts/rl_ownfast/d41_screen.sh [jobs per arm]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-8}; L=logs/d41_screen.log
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed
G="lat,kp@,kd@,vnl@,legtq@,mc"
echo "d41 screen start $(date) commit $(git rev-parse --short HEAD) arms $ARMS" >> $L
run_arm() {      # run name, comma list of checkpoints
  local RN=$1 CKS=$2 R=""
  until R=$(ls -d $D/*_$RN 2>/dev/null | grep -v smoke | tail -1) && [ -n "$R" ]; do sleep 30; done
  for N in ${CKS//,/ }; do
    until [ -f $R/model_${N}_jit.pt ] || grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
    sleep 10
    [ -f $R/model_${N}_jit.pt ] || { echo "MISSING $RN $N" >> $L; continue; }
    cp runs/m36b_6997/deploy.yaml $R/deploy.yaml
    $PY eval_critic/run_limits.py --policy $R/model_${N}_jit.pt --label ${RN}_$N --groups $G --jobs $J >> $L 2>&1
    echo "screen ${RN}_$N done $(date)" >> $L
  done
  until grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
  grep -q "TRAIN_EXIT 0" logs/$RN.log || { echo "TRAIN FAILED $RN" >> $L; return; }
  P=$(ls $R/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1/' | sort -n | tail -1)
  cp runs/m36b_6997/deploy.yaml $R/deploy.yaml
  LB=${RN}_$P; P=$R/model_${P}_jit.pt
  $PY eval_critic/run_limits.py --policy $P --label $LB --groups $G --jobs $J >> $L 2>&1
  $PY eval_critic/run_sim2real.py --policy $P --label $LB --groups w_,wt_ --jobs $J >> $L 2>&1
  echo "final ${LB} done $(date)" >> $L
}
for A in $ARMS; do run_arm ${A%%:*} ${A#*:} & done
wait
echo "D41_SCREENS_DONE $(date)" >> $L
