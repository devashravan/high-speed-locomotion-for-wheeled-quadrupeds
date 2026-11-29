#!/usr/bin/env bash
# Objective B1 trial (the team lead 27 Nov "Build the fine-tune"; Codex 115 / 116): 40 updates (10 critic warm-up + 30 actor),
# 4096 envs, then the checkpoint tests. One job at a time.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
free -g | sed -n 2p; df -h / | tail -1
tmux kill-session -t claude_b1 2>/dev/null
rm -f speed/b1_b1a.txt
tmux new -d -s claude_b1 "bash tools/b1_run.sh 40 4096 b1a; bash tools/b1_watch.sh b1a"
sleep 2; tmux ls | grep claude
for i in $(seq 1 ${1:-40}); do
  grep -q B1_WATCH_DONE speed/b1_b1a.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; grep -a "b1a exit" b1a.log; cat speed/b1_b1a.txt
