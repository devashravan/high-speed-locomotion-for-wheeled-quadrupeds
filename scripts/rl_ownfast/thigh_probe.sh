#!/usr/bin/env bash
# Thigh-use probes on r9tb @89 (1 Dec, owner: front thighs barely drive; Robust3 drives them at the limit but self-
# collides at 15-20 ms). No training, sprint gate 5.5:6.5: front-thigh drive (pwrap_of.py tkf 0.5 / 1.0 / 1.5 N m per
# rad/s of backward sweep), front stroke +10 % (agft), front-thigh phase lead 0.2 (ld, ldm=ft). Gate groups dash, dash65, gain, launch, obst; flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-12}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/thigh_probe.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; RB=$HOME/eval_17nov/robust3_1000_v7.0/model_1000_jit.pt
O=ext/thigh; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "thigh probe start $(date) commit $(git rev-parse --short HEAD)" >> $L
# (the blend toward Robust3 is not possible: Robust3 takes a 12-frame, 720-d input, r9tb gives 6 frames)
$PY scripts/rl_ownfast/pwrap_of.py $T $O/tk15.pt "gate=5.5:6.5,tkf=1.5" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/agf10.pt "gate=5.5:6.5,agft=0.10,agc_ft=1.07" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/ldf20.pt "gate=5.5:6.5,ld=0.2,ldm=ft" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/tk05.pt "gate=5.5:6.5,tkf=0.5" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/tk10.pt "gate=5.5:6.5,tkf=1.0" >> $L 2>&1
for v in tk10 ldf20 agf10 tk05 tk15; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label th_$v --laws flip --groups dash,dash65,gain,launch,obst --jobs $J >> $L 2>&1
done
echo "thigh probe done $(date)" >> $L
