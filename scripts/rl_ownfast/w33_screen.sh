#!/usr/bin/env bash
# Plan 39 W1 screens: for each arm (run names in $ARMS) at each checkpoint in $CKS, the 33-35 rad/s wheel cases (run_sim2real
# w_*) and a nominal retention screen (gate flip: dash, dash65, track, mid, lat, obst, payload, stand); full battery at
# the last checkpoint. usage: ARMS="w33a w33b w33c" CKS="5450 5600 5700 5800 5842" bash scripts/rl_ownfast/w33_screen.sh [jobs]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-16}; L=logs/w33_screen.log
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed
LAST=${CKS##* }
echo "w33 screen start $(date) commit $(git rev-parse --short HEAD) arms $ARMS cks $CKS" >> $L
for N in $CKS; do
  for RN in $ARMS; do
    R=$(ls -d $D/*_$RN | tail -1)
    until [ -f $R/model_${N}_jit.pt ] || grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
    sleep 10; P=$R/model_${N}_jit.pt
    [ -f $P ] || { echo "MISSING $RN $N" >> $L; continue; }
    cp runs/m22_5342/deploy.yaml $R/deploy.yaml
    $PY eval_critic/run_sim2real.py --policy $P --label ${RN}_$N --groups w_ --jobs $J >> $L 2>&1
    $PY eval_critic/run_gate.py --policy $P --label ${RN}_$N --laws flip --groups dash,dash65,track,mid,lat,obst,payload,stand --jobs $J >> $L 2>&1
    if [ "$N" = "$LAST" ]; then
      $PY eval_critic/run_gate.py --policy $P --label ${RN}_$N --laws flip,plateau --jobs $J >> $L 2>&1
      $PY eval_critic/run_sim2real.py --policy $P --label ${RN}_$N --jobs $J >> $L 2>&1
      $PY eval_critic/run_grass_battery.py --policy $P --label ${RN}_$N --jobs $J >> $L 2>&1
      $PY eval_critic/run_multiseed.py --policy $P --label ${RN}_$N --mid --jobs $J >> $L 2>&1
      $PY eval_critic/run_cmdsweep.py --policy $P --label ${RN}_$N --lats 0,10,15,20 --jobs $J >> $L 2>&1
    fi
    echo "screen ${RN}_$N done $(date)" >> $L
  done
done
echo "w33 screen all done $(date)" >> $L
