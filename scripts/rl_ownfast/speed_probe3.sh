#!/usr/bin/env bash
# Round 3 probe (1 Dec night): does the rear-thigh lead stack on r9tb @89? Wrappers ld20 / ld30 on r9tb @89, flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-8}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/speed_probe3.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); O=ext/probe3; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "probe3 start $(date) commit $(git rev-parse --short HEAD) base $R" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $R/model_89_jit.pt $O/t_ld20.pt "gate=5:6,ld=0.2,ldm=rt" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $R/model_89_jit.pt $O/t_ld30.pt "gate=5:6,ld=0.3,ldm=rt" >> $L 2>&1
for v in t_ld20 t_ld30; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label pr3_$v --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
done
echo "probe3 done $(date)" >> $L
