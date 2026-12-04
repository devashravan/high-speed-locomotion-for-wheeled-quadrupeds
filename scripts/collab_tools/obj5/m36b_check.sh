#!/usr/bin/env bash
# Training machine (4 Dec, objective 5, m36): Codex 254 gate battery for one m36 checkpoint, 12 seeds (0-11), measured
# curve + mirrored braking. Usage: bash m35_check.sh <iteration>   (waits for model_<it>_jit.pt; 8 jobs while training
# runs, 18 after TRAIN_EXIT). Label m36_<it>; parts a-e merged into zero5_m36b_<it>.json; ends with M36B_C<it>_EXIT.
#   a: slope15, slope25, blocks10, dash0          W 35 / 34 / 33
#   b: un2c7, un4c7, un6c7, blk5c7, un4c4, un4c5, blk5c5, pl10, pl10f, pl10s, pl10u4, dash20, cmd2-6, turn, uneven   W 34
#   c: push, brake                                W 34 / 33
#   d: dash0                                      W 28
set -u
IT=$1
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until ls $R/*_m36b/model_${IT}_jit.pt > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ls -d $R/*_m36b | tail -1)
P=$H/ckpt/pkg_m36b_$IT; mkdir -p $P
cp $L/model_${IT}_jit.pt $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
LOG=m36b_c$IT.log
echo "start $(date +%H:%M) $L" > $LOG
J=8; grep -q TRAIN_EXIT $H/m16p/m36b.log 2>/dev/null && J=18
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=$J MUJOCO_GL=egl PYTHONUTF8=1
run() { part=$1; cells=$2; ws=$3
  Z5_CELLS=$cells $PY -W ignore zero5.py run m36b_$IT=$P 0-11 $ws >> $LOG 2>&1
  cp zero5_m36b_$IT.json zero5_m36b_${IT}_$part.json; }
run a slope15,slope25,blocks10,dash0,blk5c7,un4c7 35,34,33
run b un2c7,un4c7,un6c7,un8c7,blk5c7,blk10c4,un4c4,un4c5,blk5c5,pl10,pl10f,pl10s,pl10u4,dash20,cmd2,cmd3,cmd4,cmd5,cmd6,turn,uneven 34
run c push,brake 34,33
run d dash0 28
$PY -c "import json; json.dump(sum((json.load(open('zero5_m36b_${IT}_' + p + '.json')) for p in 'abcd'), []), open('zero5_m36b_${IT}.json', 'w'))"
echo M36B_C${IT}_EXIT >> $LOG
df -Pm / | tail -1 >> $LOG
