#!/usr/bin/env bash
# wait (max ~40 min) for the a1e watcher to finish, then print its table
F=$HOME/claude_stab/speed/a1_a1e.txt
for i in $(seq 1 160); do
  grep -q WATCH_DONE $F 2>/dev/null && break
  sleep 15
done
date +%H:%M
grep -a "exit" $HOME/claude_stab/a1e.log
ls $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1e/ | grep jit | tr '\n' ' '; echo
cat $F
tmux ls 2>/dev/null | grep claude
free -g | sed -n 2p
df -h / | tail -1
