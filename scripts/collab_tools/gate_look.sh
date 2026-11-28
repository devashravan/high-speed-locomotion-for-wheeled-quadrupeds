#!/usr/bin/env bash
cd $HOME/claude_stab
ls -la speed/ys_final_*.txt 2>/dev/null
ls tools/stance_gate.sh tools/p1_sweep.py tools/launch_eval.py tools/speed_sweep.py tools/yaw_trans.py tools/yaw_topview.py tools/deva_sweep.sh tools/sweep93.py tools/selfcol_pairs.py
grep -A3 "velocity_limit\|lin_vel_x\|max_lin" ckpt/pkg_tqwa_750_c70/params/deploy.yaml | head -12
df -h ~ | tail -1
tmux ls 2>/dev/null | grep claude
