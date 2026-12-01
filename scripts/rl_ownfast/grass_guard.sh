#!/usr/bin/env bash
# 1 Dec: football-ground battery (eval_critic/run_grass_battery.py) for r7t2 @70, r9tb @89, m13 @2980; then same-side
# wheel guard probes (pwrap_of.py pg*) on r9tb @89: dash / gain / obstacle gate groups + the multi-seed edge set.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/grass_guard.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r7t2 | tail -1)/model_70_jit.pt; R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt
echo "grass start $(date) commit $(git rev-parse --short HEAD)" >> $L
for x in "$T r9tb_89" "$B r7t2_70" "ext/m13_2980/final.pt m13_2980"; do set -- $x
  $PY eval_critic/run_grass_battery.py --policy $1 --label $2 --jobs $J >> $L 2>&1; done
$PY eval_critic/run_grass_battery.py --summary r7t2_70 r9tb_89 m13_2980 >> $L 2>&1
echo "grass done $(date)" >> $L
O=ext/guard; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
$PY scripts/rl_ownfast/pwrap_of.py $T $O/g1.pt "pgd=0.22,pgw=0.04,pgt=0.05,pgv=1.0,pgf=0.3,pgr=0.3" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/g2.pt "pgd=0.22,pgw=0.04,pgt=0.05,pgv=1.0,pgf=0.3,pgr=0.3,pgtf=0.15,pgtr=0.15" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/g3.pt "pgd=0.24,pgw=0.05,pgt=0.05,pgv=1.0,pgf=0.3,pgr=0.3,pgtf=0.15,pgtr=0.15" >> $L 2>&1
for v in g1 g2 g3; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label gd_$v --laws flip --groups dash,gain,obst --jobs $J >> $L 2>&1
  $PY eval_critic/run_multiseed.py --policy $O/$v.pt --label gd_$v --jobs $J >> $L 2>&1
done
$PY eval_critic/run_multiseed.py --summary r9tb_89 gd_g1 gd_g2 gd_g3 >> $L 2>&1
echo "guard done $(date)" >> $L
