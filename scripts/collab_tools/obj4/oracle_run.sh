#!/usr/bin/env bash
# Training machine (4 Dec, drift fix oracle check): m22 under the scripted 3 -> 20 ms jump with an oracle stance shift
# (front wheels forward, rear back) timed from the jump: 30 mm at once, 60 mm at once, 60 mm after 60 ms. Sham = m22's.
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj4
export R_PY=$PY R_EV=$H/rith_slope R_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml R_JOBS=14 MUJOCO_GL=egl PYTHONUTF8=1
R_ORACLE="30,-30,0,0.3" $PY -W ignore replay.py run m22_or30=$H/ckpt/pkg_m22 > oracle.log 2>&1
R_ORACLE="60,-60,0,0.3" $PY -W ignore replay.py run m22_or60=$H/ckpt/pkg_m22 >> oracle.log 2>&1
R_ORACLE="60,-60,0.06,0.3" $PY -W ignore replay.py run m22_or60d=$H/ckpt/pkg_m22 >> oracle.log 2>&1
echo OR_EXIT >> oracle.log
