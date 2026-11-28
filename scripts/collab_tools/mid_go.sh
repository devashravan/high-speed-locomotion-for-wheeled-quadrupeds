#!/usr/bin/env bash
cd $HOME/claude_stab
tmux kill-session -t claude_mid 2>/dev/null
tmux new -d -s claude_mid "bash tools/mid_test.sh"
sleep 1; tmux ls | grep claude
bash tools/best_wait.sh 1
