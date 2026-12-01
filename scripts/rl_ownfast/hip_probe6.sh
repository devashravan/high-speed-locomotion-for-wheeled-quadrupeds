#!/usr/bin/env bash
# Hip-track probe round 6 (plan 34, Codex's final probe): HT with the speed levers tapered by the forward command,
# 0 at 6.5 -> full at 7.0 (mix_wrap blend r9tb -> HT's inner lever wrapper, gate 6.5:7.0), hip offsets on top as in HT.
# Pass rule (Codex): 0 flat-dash contacts; clearance >= 0.052 at commands 6.5 and 7, 15 and 20 ms; launch mu 0.2
# >= 0.385 m, <= 15 deg; obstacles >= 12/18, pushes 17/17; turf wheel contacts <= 7 / 32, 0 falls, paired time rule;
# command-7 100 m <= 16.59 / 16.68 s and no loss at 6.5. Fail -> hold r9tb.
set -u
cd ~/arpit-rl-ownfast
J=${1:-32}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/hip_probe6.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/hip; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "hip probe6 start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/mix_wrap.py $T $O/ht_in.pt $O/hu_in.pt "gate=6.5:7.0" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $O/hu_in.pt $O/hu.pt "gate=5.5:6.5,wg=30:36,ev=4.5:5.5,evo=1,fh=0.08,rh=-0.08" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
$PY eval_critic/run_gate.py --policy $O/hu.pt --label hp_hu --laws flip --groups dash,dash65,gain,launch,obst,push --jobs $J >> $L 2>&1
$PY eval_critic/run_grass_battery.py --policy $O/hu.pt --label hp_hu --jobs $J $SUB >> $L 2>&1
echo "hip probe6 done $(date)" >> $L
