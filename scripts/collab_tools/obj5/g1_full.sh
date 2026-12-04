#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 step 3b): full 12-seed check of teacher g1 (gsat.py on m22) on every zero5 cell at
# W 35 / 34 / 33, plus dash0 at held-out W 40 / 37 / 32 / 31. Compared with f112 (zero5_f112.json) and m22
# (zero5_m22.json, frozen) on the same seeds 0-11. 18 jobs.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
echo "start $(date +%H:%M)" > g1_full.log
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
rm -rf z5_runs/g1f
$PY -W ignore zero5.py run g1f=$H/ckpt/pkg_w5_g1 0-11 35,34,33 >> g1_full.log 2>&1
cp zero5_g1f.json zero5_g1f_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run g1f=$H/ckpt/pkg_w5_g1 0-11 40,37,32,31 >> g1_full.log 2>&1
cp zero5_g1f.json zero5_g1f_held.json
$PY -c "import json; json.dump(json.load(open('zero5_g1f_band.json')) + json.load(open('zero5_g1f_held.json')), open('zero5_g1f.json', 'w'))"
$PY zero5.py report g1f >> g1_full.log 2>&1
echo G1F_EXIT >> g1_full.log
df -Pm / | tail -1 >> g1_full.log
