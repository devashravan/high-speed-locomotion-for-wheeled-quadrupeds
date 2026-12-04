#!/usr/bin/env bash
# Training machine (4 Dec, objective 5 step 2): after the cap screen, screen the folded start point f112 (m22 with
# wheel-speed inputs x 1.1218 in the first layer) on every zero5 cell at W 35 / 34 / 33, and the 100 m dash at the
# held-out limits 40 / 37 / 32 / 31; seeds 0-11, 14 jobs (training runs on the GPU in parallel).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q CAP_EXIT cap_screen.log 2>/dev/null; do sleep 30; done
mkdir -p $H/ckpt/pkg_w5_f112; cp $H/ckpt/pkg_m22/deploy.yaml $H/ckpt/pkg_w5_f112/; cp f112_final.pt $H/ckpt/pkg_w5_f112/final.pt
echo "start $(date +%H:%M)" > fold_screen.log
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=14 MUJOCO_GL=egl PYTHONUTF8=1
$PY -W ignore zero5.py run f112=$H/ckpt/pkg_w5_f112 0-11 35,34,33 >> fold_screen.log 2>&1
cp zero5_f112.json zero5_f112_band.json
Z5_CELLS=dash0 $PY -W ignore zero5.py run f112=$H/ckpt/pkg_w5_f112 0-11 40,37,32,31 >> fold_screen.log 2>&1
cp zero5_f112.json zero5_f112_held.json
$PY - >> fold_screen.log 2>&1 <<'EOF'
import json
a = json.load(open("zero5_f112_band.json")); b = json.load(open("zero5_f112_held.json"))
json.dump(a + b, open("zero5_f112.json", "w"))
EOF
$PY zero5.py report f112 >> fold_screen.log 2>&1
echo FOLD_EXIT >> fold_screen.log
df -Pm / | tail -1 >> fold_screen.log
