#!/usr/bin/env bash
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
free -g | sed -n 2p; df -h / | tail -1
tmux kill-session -t claude_b1 2>/dev/null
tmux new -d -s claude_b1 "bash tools/delay_sweep.sh"
for i in $(seq 1 ${1:-18}); do
  grep -q B1_DELAY_DONE speed/b1_delay.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; ls speed/b1_delay | wc -l; cat speed/b1_delay.txt
