#!/usr/bin/env bash
# Football-ground battery v2 (turf model recalibrated) for r9tb @89, r7t2 @70, m13 @2980. Waits for grass_guard.sh.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/grass2.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt; T=$(ls -d $D/*_r9tb | tail -1)/model_89_jit.pt
until grep -q "guard done" logs/grass_guard.log; do sleep 30; done
echo "grass2 start $(date) commit $(git rev-parse --short HEAD)" >> $L
for x in "$T r9tb_89" "$B r7t2_70" "ext/m13_2980/final.pt m13_2980"; do set -- $x
  $PY eval_critic/run_grass_battery.py --policy $1 --label $2 --jobs $J >> $L 2>&1; done
$PY eval_critic/run_grass_battery.py --summary r7t2_70 r9tb_89 m13_2980 >> $L 2>&1
echo "grass2 done $(date)" >> $L
