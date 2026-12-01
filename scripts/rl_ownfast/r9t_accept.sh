#!/usr/bin/env bash
# r9tb acceptance checks (plan 30, Codex round 3): matched multi-seed under the plateau law for r7t2 @70 and r9tb @89,
# and milder stacked leads (ld 0.10 / 0.15) on r9tb @89 without training.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/r9t_accept.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt; R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt
O=ext/probe3; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "accept start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $T $O/t_ld10.pt "gate=5:6,ld=0.1,ldm=rt" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/t_ld15.pt "gate=5:6,ld=0.15,ldm=rt" >> $L 2>&1
for v in t_ld15 t_ld10; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label pr3_$v --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
done
for x in "$T r9tb_89" "$B r7t2_70"; do set -- $x; $PY eval_critic/run_multiseed.py --policy $1 --label $2 --law plateau --mid --jobs $J >> $L 2>&1; done
$PY eval_critic/run_multiseed.py --summary r7t2_70 r9tb_89 --law plateau >> $L 2>&1
echo "accept done $(date)" >> $L
