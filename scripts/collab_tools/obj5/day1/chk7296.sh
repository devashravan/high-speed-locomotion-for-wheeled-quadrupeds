#!/usr/bin/env bash
until grep -q CHECK_EXIT $HOME/claude_stab/obj5/hw2/m37a_7200.out 2>/dev/null; do sleep 20; done
sleep 5
tmux kill-session -t =claude_chain1
nice -n 5 bash $HOME/claude_stab/obj5/day1/m37_check.sh m37a 7296 nominal,miss2,tick2,drift100,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt 6.5,7.0 24
