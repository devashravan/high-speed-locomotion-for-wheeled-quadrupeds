#!/usr/bin/env bash
# r9s multi-seed edge-case check (plan 30): r7t2 @70, r9sa @89, r9sb @89, flip law. usage: bash scripts/rl_ownfast/r9s_ms.sh [jobs]
set -u
cd ~/arpit-rl-ownfast
J=${1:-24}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/r9s_ms.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt
A=$(ls -d $D/*_r9sa | tail -1)/model_89_jit.pt; S=$(ls -d $D/*_r9sb | tail -1)/model_89_jit.pt
echo "ms start $(date) commit $(git rev-parse --short HEAD)" >> $L
for x in "$B r7t2_70" "$A r9sa_89" "$S r9sb_89"; do set -- $x; $PY eval_critic/run_multiseed.py --policy $1 --label $2 --jobs $J >> $L 2>&1; done
$PY eval_critic/run_multiseed.py --summary r7t2_70 r9sa_89 r9sb_89 >> $L 2>&1
echo "ms done $(date)" >> $L
