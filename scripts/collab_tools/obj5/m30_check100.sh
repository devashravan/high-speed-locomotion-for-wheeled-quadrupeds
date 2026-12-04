#!/usr/bin/env bash
# Training machine (4 Dec, objective 5): the m30 decision point at +100 updates (Codex 248), run WHILE training
# continues (8 evaluator jobs, not 18). Waits for model_6100_jit.pt; 12 seeds, measured curve + mirrored braking:
# dash0 + push + brake at W 34 / 33, dash0 at W 28, cmd 3-6 at W 34 / 28. Ends with M30_C100_EXIT.
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until ls $R/*_m30/model_6100_jit.pt > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ls -d $R/*_m30 | tail -1)
P=$H/ckpt/pkg_m30c_6100; mkdir -p $P
cp $L/model_6100_jit.pt $P/final.pt; cp $H/ckpt/pkg_m22/deploy.yaml $P/
echo "start $(date +%H:%M) $L" > m30_c100.log
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1
Z5_CELLS=dash0,push,brake $PY -W ignore zero5.py run m30c_6100=$P 0-11 34,33 >> m30_c100.log 2>&1
cp zero5_m30c_6100.json zero5_m30c_6100_a.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run m30c_6100=$P 0-11 28 >> m30_c100.log 2>&1
cp zero5_m30c_6100.json zero5_m30c_6100_b.json
Z5_CELLS=cmd3,cmd4,cmd5,cmd6 $PY -W ignore zero5.py run m30c_6100=$P 0-11 34,28 >> m30_c100.log 2>&1
cp zero5_m30c_6100.json zero5_m30c_6100_c.json
$PY -c "import json; json.dump(sum((json.load(open('zero5_m30c_6100_' + p + '.json')) for p in 'abc'), []), open('zero5_m30c_6100.json', 'w'))"
echo M30_C100_EXIT >> m30_c100.log
