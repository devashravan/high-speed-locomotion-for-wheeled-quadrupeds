#!/usr/bin/env bash
# wait (max ~45 min) for the a1d watcher to finish, then print its table
F=$HOME/claude_stab/speed/a1_a1d.txt
for i in $(seq 1 180); do
  grep -q WATCH_DONE $F 2>/dev/null && break
  sleep 15
done
date +%H:%M
cat $F
tmux ls 2>/dev/null | grep claude
free -g | sed -n 2p
df -h / | tail -1
