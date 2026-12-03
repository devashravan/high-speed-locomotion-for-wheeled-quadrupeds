#!/usr/bin/env bash
# Oracle variants 2 (4 Dec): bigger late shift; short early shift (what a 6-frame stateless rule could hold).
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj4
export R_PY=$PY R_EV=$H/rith_slope R_XML=$H/rith_slope/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml R_JOBS=12 MUJOCO_GL=egl PYTHONUTF8=1
R_ORACLE="90,-90,0.06,0.3" $PY -W ignore replay.py run m22_or90d=$H/ckpt/pkg_m22 > oracle2.log 2>&1
R_ORACLE="60,-60,0.04,0.12" $PY -W ignore replay.py run m22_or60s=$H/ckpt/pkg_m22 >> oracle2.log 2>&1
echo OR2_EXIT >> oracle2.log
