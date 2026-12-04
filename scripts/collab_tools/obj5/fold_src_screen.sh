#!/usr/bin/env bash
# Mars (4 Dec): where does T6's rear calf-hip fold come from? m22 (T6's base network), g1 (m26's teacher), T5 (T6
# without command feedback). 12 seeds, dash0 + push at W 34 / 33, zero5 default (measured curve, mirror braking).
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > foldsrc.log
Z5_CELLS=dash0,push $PY -W ignore zero5.py run m22f=$H/ckpt/pkg_m22 g1f=$H/ckpt/pkg_w5_g1 t5f=$H/ckpt/pkg_t5w34 0-11 34,33 >> foldsrc.log 2>&1
echo FOLDSRC_EXIT >> foldsrc.log
df -Pm / | tail -1 >> foldsrc.log
