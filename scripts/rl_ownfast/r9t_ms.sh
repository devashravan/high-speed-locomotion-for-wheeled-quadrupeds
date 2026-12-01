#!/usr/bin/env bash
# r9t multi-seed check (plan 30): mid-speed on 3 more seeds for r7t2 / r9ta / r9tb, the edge-case set for r9ta / r9tb (flip).
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/r9t_ms.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt
A=$(ls -d $D/*_r9ta | tail -1)/model_89_jit.pt; T=$(ls -d $D/*_r9tb | tail -1)/model_89_jit.pt
echo "ms start $(date) commit $(git rev-parse --short HEAD)" >> $L
for x in "$T r9tb_89" "$B r7t2_70" "$A r9ta_89"; do set -- $x; $PY eval_critic/run_multiseed.py --policy $1 --label $2 --mid --jobs $J >> $L 2>&1; done
$PY eval_critic/run_multiseed.py --summary r7t2_70 r9sb_89 r9ta_89 r9tb_89 >> $L 2>&1
echo "ms done $(date)" >> $L
