#!/usr/bin/env bash
# Speed probes round 5 (1 Dec evening; owner: keep r9tb's stability, launch posture, zero-command stance and low-speed
# tracking; +0.1 m/s held at BOTH commands 6.5 and 7; some robustness may be traded within a safe limit; gait not much
# changed). No hip offsets (they cost speed at 6.5). Speed levers (rear-thigh lead, front stroke +10 %) behind the wheel
# gate 34:38 and r9tb's own speed estimate (it reads 0.4-0.6 m/s low in the sprint, so HS1's 5.5:6.2 is only ~half on
# at command 6.5). V1 est 5.0:5.7, V2 5.2:5.9, V3 lead 0.4 at 5.5:6.2, V4 lead 0.35 at 5.2:5.9.
# Groups dash, dash65, gain, launch, obst, push, stand, track + grass turf / long subset; flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-32}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/speed_probe5.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; O=ext/spd; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "speed probe5 start $(date) commit $(git rev-parse --short HEAD)" >> $L
B="gate=5.5:6.5,wg=34:38,ldm=rt,agft=0.10,agc_ft=1.07"
$PY scripts/rl_ownfast/pwrap_of.py $T $O/v1.pt "$B,ev=5.0:5.7,ld=0.3" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/v2.pt "$B,ev=5.2:5.9,ld=0.3" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/v3.pt "$B,ev=5.5:6.2,ld=0.4" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/v4.pt "$B,ev=5.2:5.9,ld=0.35" >> $L 2>&1
SUB="--cases $(PYTHONPATH=eval_critic $PY -c 'import run_grass_battery as g; print(",".join(n for _, n, _ in g.cases() if ("_turf_" in n or "_long_" in n) and "_lat0_" not in n and n[-1] in "01"))')"
for v in v1 v2 v3 v4; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label sp_$v --laws flip --groups dash,dash65,gain,launch,obst,push,stand,track --jobs $J >> $L 2>&1
  $PY eval_critic/run_grass_battery.py --policy $O/$v.pt --label sp_$v --jobs $J $SUB >> $L 2>&1
done
echo "speed probe5 done $(date)" >> $L
