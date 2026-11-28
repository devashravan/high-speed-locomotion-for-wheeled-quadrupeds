#!/usr/bin/env bash
cd $HOME/claude_stab
date +%H:%M
grep -a "exit" a1e.log
ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1e/ | grep jit | tr '\n' ' '; echo
cat speed/a1_a1e_done.txt | tr '\n' ' '; echo
cat speed/a1_a1e.txt
pgrep -af "a1_watch|s0_eval|stop_eval|speed_sweep|yaw_gate" | cut -c1-120 | head
