#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
until [ -f day1/f04full.done ]; do sleep 20; done
F=nominal,miss2,tick2,drift100,jump,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt
( HW_PKG=pkg_m36b_g04 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py ff_m36b_g04 6.5,7.0 12 14 $F dash,push,brake,un4 34 > hw2/ff_m36b_g04.out 2>&1 ) &
( export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=10 MUJOCO_GL=egl PYTHONUTF8=1
  nice -n 5 $Z5_PY -W ignore zero5.py run sk_g04=$HOME/claude_stab/ckpt/pkg_m36b_g04 0-11 34 > day1/skills_g04.log 2>&1 ) &
wait
echo G04_EXIT > day1/g04.done
