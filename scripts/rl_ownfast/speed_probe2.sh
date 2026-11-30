#!/usr/bin/env bash
# Round 2 of the no-training speed probes on r7t2 @70 (1 Dec night): the rear-thigh lead (best of round 1) in variants,
# plus the 6.5 m/s dash group for the base and every variant. usage: bash scripts/rl_ownfast/speed_probe2.sh [jobs]
set -u
cd ~/arpit-rl-ownfast
J=${1:-16}; PY=$HOME/.conda/envs/dhav/bin/python
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt
O=ext/probe; mkdir -p $O; L=logs/speed_probe2.log
echo "probe2 start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ld30.pt "gate=5:6,ld=0.3,ldm=rt" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ld20rtk.pt "gate=5:6,ld=0.2,ldm=rtk" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ld20ag10.pt "gate=5:6,ld=0.2,ldm=rt,agrt=0.10,agc_rt=0.92" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ld20k2.pt "gate=5:6,ld=0.2,ldm=rt,ldk=2" >> $L 2>&1
$PY eval_critic/run_gate.py --policy $B --label r7t2_70 --laws flip --groups dash65 --jobs $J >> $L 2>&1
$PY eval_critic/run_gate.py --policy $O/ld20.pt --label pr_ld20 --laws flip --groups dash65 --jobs $J >> $L 2>&1
for v in ld30 ld20rtk ld20ag10 ld20k2; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label pr_$v --laws flip --groups dash,dash65,launch,gain --jobs $J >> $L 2>&1
done
echo "probe2 done $(date)" >> $L
