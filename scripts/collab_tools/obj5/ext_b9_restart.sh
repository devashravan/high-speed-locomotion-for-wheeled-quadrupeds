#!/usr/bin/env bash
# Runs ON MARS: finish the m36b @6900 extended screen (143 / 144 cached; my prefix-matching kill stopped it).
cd $HOME/claude_stab/obj5
tmux new -d -s claude_extnine "cd $HOME/claude_stab/obj5; export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=4 MUJOCO_GL=egl PYTHONUTF8=1; Z5_CELLS=blocks10,push \$Z5_PY -W ignore zero5.py run x_m36b_6900=$HOME/claude_stab/ckpt/pkg_m36b_6900 12-35 35,34,33 > ext_b9.log 2>&1; echo EXT_EXIT >> ext_b9.log"
tmux ls | grep claude
