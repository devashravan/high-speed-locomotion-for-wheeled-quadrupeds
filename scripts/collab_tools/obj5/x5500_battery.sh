#!/usr/bin/env bash
# Mars (4 Dec): full zero5 battery of model_5500 (friend's ww1 @5500, exported with mirror averaging into our jit;
# collab/obj5/ext_5500_export.py) — 12 seeds, all cells, W 35 / 34 / 33, plus the dash at W 30 / 28 / 26.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
P=$H/ckpt/pkg_x5500
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > x5500_battery.log
$PY -W ignore zero5.py run x5500f=$P 0-11 35,34,33 >> x5500_battery.log 2>&1
cp zero5_x5500f.json zero5_x5500f_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run x5500f=$P 0-11 30,28,26 >> x5500_battery.log 2>&1
cp zero5_x5500f.json zero5_x5500f_low.json
$PY -c "import json; json.dump(json.load(open('zero5_x5500f_band.json')) + json.load(open('zero5_x5500f_low.json')), open('zero5_x5500f.json', 'w'))"
echo X5500_BATTERY_EXIT >> x5500_battery.log
df -Pm / | tail -1 >> x5500_battery.log
