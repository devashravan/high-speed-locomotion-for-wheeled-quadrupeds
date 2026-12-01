#!/usr/bin/env bash
# Hip-track probes round 3 (plan 34, Codex): keep the launch (mu 0.2 >= 0.385 m, <= 15 deg) on r9tb's targets.
# HC-W: HC with the offset wheel-speed gate 34:38; HC-E: HC + estimator veto (r9tb's own speed estimate, 4.5:5.5 m/s,
# evo=1 = also on the offsets: a slipping launch spins the wheels fast while the body is slow); HF-E: offsets only + ev.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe3.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe3 start $(date) commit $(git rev-parse --short HEAD)" >> $L
HC="fh=0.08,rh=-0.08,ld=0.3,ldm=rt,agft=0.10,agc_ft=1.07"
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hcw.pt "gate=5.5:6.5,wg=34:38,$HC" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hce.pt "gate=5.5:6.5,wg=30:36,ev=4.5:5.5,evo=1,$HC" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hfe.pt "gate=5.5:6.5,wg=30:36,ev=4.5:5.5,evo=1,fh=0.08,rh=-0.08" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for v in hce hcw hfe; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label hp_$v --laws flip --groups dash,dash65,gain,launch,obst,push --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label hp_$v --jobs $J $SUB >> $L 2>&1
done
echo "hip probe3 done $(date)" >> $L
