#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
until [ -f day1/joff_full.done ]; do sleep 30; done
export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=20 MUJOCO_GL=egl PYTHONUTF8=1
nice -n 5 $Z5_PY -W ignore zero5.py run sk_fo08=$HOME/claude_stab/ckpt/pkg_m36b_fo08 sk_fo10=$HOME/claude_stab/ckpt/pkg_m36b_fo10 0-11 34 > day1/skills.log 2>&1
echo SKILLS_EXIT >> day1/skills.log
