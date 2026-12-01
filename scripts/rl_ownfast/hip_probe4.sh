#!/usr/bin/env bash
# Hip-track probe round 4 (plan 34): round 3 showed the launch regression comes from the speed levers (rear lead,
# front stroke), not from the hip offsets (HF-E passes 0.389 m / 14 deg). Gate the levers late: estimator veto 5.5:6.2
# (a slipping launch never reads that fast) with the wheel gate 34:38. HS1: + lead 0.3 + front stroke +10 %;
# HS2: + lead 0.3 only.
set -u
cd ~/arpit-rl-ownfast
J=${1:-32}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe4.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe4 start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hs1.pt "gate=5.5:6.5,wg=34:38,ev=5.5:6.2,evo=1,fh=0.08,rh=-0.08,ld=0.3,ldm=rt,agft=0.10,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hs2.pt "gate=5.5:6.5,wg=34:38,ev=5.5:6.2,evo=1,fh=0.08,rh=-0.08,ld=0.3,ldm=rt" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for v in hs1 hs2; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label hp_$v --laws flip --groups dash,dash65,gain,launch,obst,push --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label hp_$v --jobs $J $SUB >> $L 2>&1
done
echo "hip probe4 done $(date)" >> $L
