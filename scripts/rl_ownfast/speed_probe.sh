#!/usr/bin/env bash
# No-training speed probes on r7t2 @70 (1 Dec night): m13-line wrappers (lboost_wrap.py = own-fast lboost.py,
# pwrap_of.py = own-fast pwrap.py, both copied unchanged from c0ee90d), centres measured on r7t2's own sprint.
# usage (server, repo root): bash scripts/rl_ownfast/speed_probe.sh [jobs]
set -u
cd ~/arpit-rl-ownfast
J=${1:-16}; PY=$HOME/.conda/envs/dhav/bin/python
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt
O=ext/probe; mkdir -p $O; L=logs/speed_probe.log
cp $(dirname $B)/params/deploy.yaml $O/deploy.yaml      # the evaluator reads deploy.yaml next to the policy
echo "probe start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/lboost_wrap.py $B $O/lb44.pt "bf=4,br=4,w=20:32" >> $L 2>&1
$PY scripts/rl_ownfast/lboost_wrap.py $B $O/lb22.pt "bf=2,br=2,w=20:32" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ag10.pt "gate=5:6,agrt=0.10,agc_rt=0.92" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $B $O/ld20.pt "gate=5:6,ld=0.2,ldm=rt" >> $L 2>&1
$PY scripts/rl_ownfast/lboost_wrap.py $O/ag10.pt $O/lb44ag10.pt "bf=4,br=4,w=20:32" >> $L 2>&1
for v in lb44 lb22 ag10 ld20 lb44ag10; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label pr_$v --laws flip --groups dash,launch,gain --jobs $J >> $L 2>&1
done
echo "probe done $(date)" >> $L
