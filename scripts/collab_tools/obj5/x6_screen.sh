#!/usr/bin/env bash
# Mars (4 Dec): X6 teacher = model_5500 + T6's command feedback (x6teach.py, k 1 / 2). 12 seeds, zero5 default
# (measured curve, mirror braking): cmd 2-6 at W 34 / 33 / 28, dash0 + push at W 34 / 33, dash0 at W 30 / 28 / 26.
# Ends with X6_EXIT. Packages copied from the laptop to ckpt/pkg_x6k1, pkg_x6k2 first.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > x6.log
for k in 1 2; do
  P=$H/ckpt/pkg_x6k$k
  Z5_CELLS=cmd2,cmd3,cmd4,cmd5,cmd6 $PY -W ignore zero5.py run x6k$k=$P 0-11 34,33,28 >> x6.log 2>&1
  cp zero5_x6k$k.json zero5_x6k${k}_trk.json
  Z5_CELLS=dash0,push $PY -W ignore zero5.py run x6k$k=$P 0-11 34,33 >> x6.log 2>&1
  cp zero5_x6k$k.json zero5_x6k${k}_band.json
  Z5_CELLS=dash0 $PY -W ignore zero5.py run x6k$k=$P 0-11 30,28,26 >> x6.log 2>&1
  cp zero5_x6k$k.json zero5_x6k${k}_low.json
  $PY -c "import json; json.dump(sum((json.load(open('zero5_x6k$k' + '_' + p + '.json')) for p in ('trk', 'band', 'low')), []), open('zero5_x6k$k.json', 'w'))"
  echo "DONE x6k$k $(date +%H:%M)" >> x6.log
done
echo X6_EXIT >> x6.log
df -Pm / | tail -1 >> x6.log
