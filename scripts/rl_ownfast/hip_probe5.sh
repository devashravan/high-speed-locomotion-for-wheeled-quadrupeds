#!/usr/bin/env bash
# Hip-track probe round 5 (plan 34): separate gates. Inner wrapper = the speed levers (rear lead 0.3, front stroke +10 %)
# behind a late estimator veto 5.5:6.2 (HS1's levers: launch-safe); outer wrapper = the hip offsets behind HF-E's gate
# (wheel 30:36, estimator 4.5:5.5, evo=1: launch-safe, turf contacts 3 / 32). HT = outer(inner(r9tb)).
set -u
cd ~/arpit-rl-ownfast
J=${1:-32}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe5.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe5 start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $T $O/ht_in.pt "gate=5.5:6.5,ev=5.5:6.2,ld=0.3,ldm=rt,agft=0.10,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $O/ht_in.pt $O/ht.pt "gate=5.5:6.5,wg=30:36,ev=4.5:5.5,evo=1,fh=0.08,rh=-0.08" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
$PY eval_critic/run_gate.py --policy $O/ht.pt --label hp_ht --laws flip --groups dash,dash65,gain,launch,obst,push --jobs $J >> $L 2>&1
$PY eval_critic/run_grass_battery.py --policy $O/ht.pt --label hp_ht --jobs $J $SUB >> $L 2>&1
echo "hip probe5 done $(date)" >> $L
