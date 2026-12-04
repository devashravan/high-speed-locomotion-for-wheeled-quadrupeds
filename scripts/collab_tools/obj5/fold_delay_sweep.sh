#!/usr/bin/env bash
# Mars (4 Dec night): do the rear-knee folds seen in m30 TRAINING (12-16 % of ended episodes end on own calf-hip even
# from the m26 start) come from the actuator lags training draws (0-30 ms)? m26 @6000 and X6 k3, dash at 10 / 30 ms,
# push at 20 / 30 ms, W 34 and W 28, 12 seeds, measured curve + mirrored braking. 8 jobs (training runs alongside).
# Waits for the +100 check to end first. Ends with FOLDDELAY_EXIT.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q M30_C100_EXIT m30_c100.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > folddelay.log
Z5_CELLS=dash10,dash30,push20,push30 $PY -W ignore zero5.py run fdm26=$H/ckpt/pkg_m26_6000 fdx6=$H/ckpt/pkg_x6k3 0-11 34,28 >> folddelay.log 2>&1
echo FOLDDELAY_EXIT >> folddelay.log
df -Pm / | tail -1 >> folddelay.log
