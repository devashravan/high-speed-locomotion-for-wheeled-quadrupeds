#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=10 MUJOCO_GL=egl PYTHONUTF8=1
nice -n 5 $Z5_PY -W ignore zero5.py run sk_f04=$HOME/claude_stab/ckpt/pkg_m36b_f04 0-11 34 > day1/skills2.log 2>&1
echo SKILLS_EXIT >> day1/skills2.log
