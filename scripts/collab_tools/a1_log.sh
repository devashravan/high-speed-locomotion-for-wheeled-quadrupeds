#!/usr/bin/env bash
# Show the state of the A1 run: tmux, last full iteration block of a1.log (colour codes stripped), checkpoint files.
cd $HOME/claude_stab
date +%H:%M; tmux ls 2>/dev/null | grep claude_a1
grep -E "Traceback|a1 exit" a1.log | tail -2
N=$(grep -n "Learning iteration" a1.log | tail -1 | cut -d: -f1)
sed -n "${N},\$p" a1.log | sed "s/\x1b\[[0-9;]*m//g" | awk '{$1=$1; print}' | grep -v "^$" | head -150
ls $(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1 | tail -1) | tr '\n' ' '
