#!/usr/bin/env bash
# Local: Mars clock, my tmux sessions, free disk, running evaluator / training processes of mine.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'date +%H:%M; tmux ls 2>/dev/null | grep claude_ || echo "no claude_ tmux"; df -Pm / | tail -1; echo "evaluators: $(pgrep -fc eval_scenario)"; free -g | sed -n 2p'
