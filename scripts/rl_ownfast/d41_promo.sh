#!/usr/bin/env bash
# Plan 41 promotion battery (5 Dec 2026): for each "<label>=<policy jit>" in $POLS, in parallel:
#   run_limits (all axes), run_limits on held-out seeds 0-5 for the delay / kp / kd sweeps, gate (plateau + flip),
#   sim2real (all groups), grass, multiseed (+ mid band), command sweep 0/10/15/20 ms, slope battery (screen set).
# Resumable (every runner skips finished cases). Log logs/d41_promo.log, final marker D41_PROMO_DONE.
#   POLS="e1_7196=<jit> m36b_6997=runs/m36b_6997/model_6997_jit.pt" bash scripts/rl_ownfast/d41_promo.sh [jobs per policy]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-16}; L=logs/d41_promo.log
echo "d41 promo start $(date) commit $(git rev-parse --short HEAD) pols $POLS" >> $L
one() {          # label, policy
  local LB=$1 P=$2
  [ -f "$(dirname $P)/deploy.yaml" ] || cp runs/m36b_6997/deploy.yaml "$(dirname $P)/deploy.yaml"
  $PY eval_critic/run_limits.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_limits.py --policy $P --label $LB --seeds 0,1,2,3,4,5 --groups lat,kp@,kd@ --jobs $J >> $L 2>&1
  $PY eval_critic/run_gate.py --policy $P --label $LB --laws plateau,flip --jobs $J >> $L 2>&1
  $PY eval_critic/run_sim2real.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $P --label $LB --mid --jobs $J >> $L 2>&1
  $PY eval_critic/run_cmdsweep.py --policy $P --label $LB --lats 0,10,15,20 --jobs $J >> $L 2>&1
  $PY eval_critic/run_slope_battery.py --policy $P --label $LB --set screen --jobs $J >> $L 2>&1
  echo "promo $LB done $(date)" >> $L
}
for X in $POLS; do one ${X%%=*} ${X#*=} & done
wait
echo "D41_PROMO_DONE $(date)" >> $L
