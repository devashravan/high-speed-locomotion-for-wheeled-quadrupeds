#!/usr/bin/env bash
# Runs ON MARS: make sure the m36b @6997 extended screen runs once, at 8 jobs.
cd $HOME/claude_stab/obj5
tmux kill-session -t claude_ext_b 2>/dev/null
sleep 2
for p in $(pgrep -f "zero5.py run x_m36b_6997"); do kill $p 2>/dev/null; done
sleep 2
echo "left: $(pgrep -fc 'zero5.py run x_m36b_6997')"
tmux new -d -s claude_ext_b "cd $HOME/claude_stab/obj5; export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1; Z5_CELLS=blocks10,push \$Z5_PY -W ignore zero5.py run x_m36b_6997=$HOME/claude_stab/ckpt/pkg_m36b_6997 12-35 35,34,33 > ext_b.log 2>&1; echo EXT_EXIT >> ext_b.log"
tmux ls | grep claude
echo "evaluators: $(pgrep -fc eval_obj4)"
