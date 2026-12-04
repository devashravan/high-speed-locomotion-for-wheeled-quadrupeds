#!/usr/bin/env bash
# Plan 40 stage 1 screens. For each "<run>:<ckpt list>" in $ARMS (ckpt numbers in the run's own numbering), when the
# checkpoint's JIT appears: the wheel plants (run_sim2real w_ and the wt_ transition cells) and a nominal retention
# screen (gate flip: dash, dash65, track, mid, lat, obst, payload, stand). After the run's TRAIN_EXIT, the full battery
# on its newest checkpoint. Everything stays in this repo (analysis/, logs/).
#   ARMS="d1a:6850,6900 d1b:50,100" bash scripts/rl_ownfast/d1_screen.sh [jobs]
set -u
cd ~/arpit-rl-ownfast
PY=$HOME/.conda/envs/dhav/bin/python; J=${1:-16}; L=logs/d1_screen.log
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed
echo "d1 screen start $(date) commit $(git rev-parse --short HEAD) arms $ARMS" >> $L
screen_one() {   # policy label
  $PY eval_critic/run_sim2real.py --policy $1 --label $2 --groups w_,wt_ --jobs $J >> $L 2>&1
  $PY eval_critic/run_gate.py --policy $1 --label $2 --laws flip --groups dash,dash65,track,mid,lat,obst,payload,stand --jobs $J >> $L 2>&1
}
run_arm() {      # run name, comma list of checkpoints
  local RN=$1 CKS=$2 R=""
  until R=$(ls -d $D/*_$RN 2>/dev/null | tail -1) && [ -n "$R" ]; do sleep 30; done
  for N in ${CKS//,/ }; do
    until [ -f $R/model_${N}_jit.pt ] || grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
    sleep 10
    [ -f $R/model_${N}_jit.pt ] || { echo "MISSING $RN $N" >> $L; continue; }
    cp runs/m36_6797/deploy.yaml $R/deploy.yaml
    screen_one $R/model_${N}_jit.pt ${RN}_$N
    echo "screen ${RN}_$N done $(date)" >> $L
  done
  until grep -q TRAIN_EXIT logs/$RN.log 2>/dev/null; do sleep 30; done
  grep -q "TRAIN_EXIT 0" logs/$RN.log || { echo "TRAIN FAILED $RN" >> $L; return; }
  P=$(ls $R/model_*_jit.pt | sed 's/.*model_\([0-9]*\)_jit.pt/\1/' | sort -n | tail -1)
  cp runs/m36_6797/deploy.yaml $R/deploy.yaml
  P=$R/model_${P}_jit.pt; LB=${RN}_$(basename $P _jit.pt | sed 's/model_//')
  screen_one $P $LB
  $PY eval_critic/run_gate.py --policy $P --label $LB --laws flip,plateau --jobs $J >> $L 2>&1
  $PY eval_critic/run_sim2real.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $P --label $LB --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $P --label $LB --mid --jobs $J >> $L 2>&1
  $PY eval_critic/run_cmdsweep.py --policy $P --label $LB --lats 0,10,15,20 --jobs $J >> $L 2>&1
  echo "final ${LB} done $(date)" >> $L
}
for A in $ARMS; do run_arm ${A%%:*} ${A#*:} & done
wait
echo "D1_SCREENS_DONE $(date)" >> $L
