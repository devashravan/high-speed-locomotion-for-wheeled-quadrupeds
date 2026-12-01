#!/usr/bin/env bash
# Hip-track probes on r9tb @89 (1 Dec): every speed lever so far stops at the same-side wheel gap (clearance 0.050-0.052
# or contacts). Front and rear wheels run in the same track; offsetting the tracks sideways (front hips out, rear hips
# in; ~0.35 m x angle of lateral shift, tyre width 0.054 m) could free the stroke. Sprint gate 5.5:6.5. HA fh 0.08 /
# rh -0.08; HB fh 0.12; HA+ / HB+ the same with rear-thigh lead 0.2 and front stroke +10 % on top.
# Gate groups dash, dash65, gain, launch, obst + grass v2 turf / long subset (15 / 20 ms, seeds 0-1); flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-20}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe start $(date) commit $(git rev-parse --short HEAD)" >> $L
S="ld=0.2,ldm=rt,agft=0.10,agc_ft=1.07"
$PY scripts/rl_ownfast/pwrap_of.py $T $O/ha.pt "gate=5.5:6.5,fh=0.08,rh=-0.08" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hb.pt "gate=5.5:6.5,fh=0.12" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/has.pt "gate=5.5:6.5,fh=0.08,rh=-0.08,$S" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/hbs.pt "gate=5.5:6.5,fh=0.12,$S" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for v in ha has hb hbs; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label hp_$v --laws flip --groups dash,dash65,gain,launch,obst --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label hp_$v --jobs $J $SUB >> $L 2>&1
done
echo "hip probe done $(date)" >> $L
