#!/usr/bin/env bash
# 6.5 m/s dash (gate group dash65) for the base and the round 1 / 2 probes; runs after speed_probe2.sh.
set -u
cd ~/arpit-rl-ownfast
J=${1:-16}; PY=$HOME/.conda/envs/dhav/bin/python
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt; O=ext/probe; L=logs/speed_probe2.log
until grep -q "probe2 done" $L; do sleep 30; done
$PY eval_critic/run_gate.py --policy $B --label r7t2_70 --laws flip --groups dash65 --jobs $J >> $L 2>&1
for v in ld20 ag10 ld30 ld20rtk ld20ag10 ld20k2; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label pr_$v --laws flip --groups dash65 --jobs $J >> $L 2>&1
done
echo "probe2b done $(date)" >> $L
