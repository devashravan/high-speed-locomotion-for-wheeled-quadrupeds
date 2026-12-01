#!/usr/bin/env bash
# Plan 31-33 measure-first (Codex): stroke-trim teachers on r9tb @89 without training: rear / front thigh swing about
# r9tb's own sprint means (rear 0.96, front 1.07 action units) shortened 5 / 10 %, sprint rows only (pwrap_of ag*).
# Grass battery v2 + flat dash / dash65 / gain / launch, flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/trim_probe.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/trim; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "trim start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $T $O/rt05.pt "gate=6:6.5,agrt=-0.05,agc_rt=0.96" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/rt10.pt "gate=6:6.5,agrt=-0.10,agc_rt=0.96" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/ft05.pt "gate=6:6.5,agft=-0.05,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/ft10.pt "gate=6:6.5,agft=-0.10,agc_ft=1.07" >> $L 2>&1
for v in rt10 ft10 rt05 ft05; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label tr_$v --laws flip --groups dash,dash65,gain,launch --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label tr_$v --jobs $J >> $L 2>&1
done
$PY eval_critic/run_grass_battery.py --summary r9tb_89 tr_rt10 tr_ft10 tr_rt05 tr_ft05 >> $L 2>&1
echo "trim done $(date)" >> $L
