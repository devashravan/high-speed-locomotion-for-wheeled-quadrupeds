#!/usr/bin/env bash
# Hip-track probes, round 2 (1 Dec): offset gated out of the launch by wheel speed (wg 30:36), stronger speed levers on
# top now that the same-side gap is freed. HF offset alone; HC + lead 0.3 + front stroke +10 %; HD + front stroke +15 %;
# HE front out 0.10 / rear in 0.05 + lead 0.3 + front stroke +15 %. Gate groups dash, dash65, gain, launch, obst, push +
# grass turf / long subset; flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-30}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe2.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe2 start $(date) commit $(git rev-parse --short HEAD)" >> $L
G="gate=5.5:6.5,wg=30:36"
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hf.pt "$G,fh=0.08,rh=-0.08" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hc.pt "$G,fh=0.08,rh=-0.08,ld=0.3,ldm=rt,agft=0.10,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hd.pt "$G,fh=0.08,rh=-0.08,ld=0.3,ldm=rt,agft=0.15,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/he.pt "$G,fh=0.10,rh=-0.05,ld=0.3,ldm=rt,agft=0.15,agc_ft=1.07" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for v in hc hd he hf; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label hp_$v --laws flip --groups dash,dash65,gain,launch,obst,push --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label hp_$v --jobs $J $SUB >> $L 2>&1
done
echo "hip probe2 done $(date)" >> $L
