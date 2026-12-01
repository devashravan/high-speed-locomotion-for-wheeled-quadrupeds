#!/usr/bin/env bash
# Thigh-use probes on r9tb @89 (1 Dec, owner: front thighs barely drive; Robust3 drives them at the limit but self-
# collides at 15-20 ms). No training: partial blend toward Robust3 @1000 on sprint rows (mix_wrap.py a=0.25 / 0.5,
# gate 5.5:6.5, straight only) and the front-thigh drive rule (pwrap_of.py tkf=0.5 / 1.0 N m per rad/s of backward
# sweep, gate 5.5:6.5). Gate groups dash, dash65, gain, launch, obst; flip law.
set -u
cd ~/arpit-rl-ownfast
J=${1:-12}; PY=$HOME/.conda/envs/dhav/bin/python; L=logs/thigh_probe.log
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=$(ls -d $D/*_r9tb | tail -1); T=$R/model_89_jit.pt; RB=$HOME/eval_17nov/robust3_1000_v7.0/model_1000_jit.pt
O=ext/thigh; mkdir -p $O; cp $R/deploy.yaml $O/deploy.yaml
echo "thigh probe start $(date) commit $(git rev-parse --short HEAD)" >> $L
$PY scripts/rl_ownfast/mix_wrap.py $T $RB $O/b25.pt "gate=5.5:6.5,a=0.25" >> $L 2>&1
$PY scripts/rl_ownfast/mix_wrap.py $T $RB $O/b50.pt "gate=5.5:6.5,a=0.5" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/tk05.pt "gate=5.5:6.5,tkf=0.5" >> $L 2>&1
$PY scripts/rl_ownfast/pwrap_of.py $T $O/tk10.pt "gate=5.5:6.5,tkf=1.0" >> $L 2>&1
for v in b25 b50 tk05 tk10; do
  $PY eval_critic/run_gate.py --policy $O/$v.pt --label th_$v --laws flip --groups dash,dash65,gain,launch,obst --jobs $J >> $L 2>&1
done
echo "thigh probe done $(date)" >> $L
