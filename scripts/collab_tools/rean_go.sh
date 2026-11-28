#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh corner_tq.py recentre_check.py rean_runs.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; echo evals $(pgrep -fc eval_scenario); tmux has-session -t =claude_rean 2>/dev/null && echo "already running" || tmux new -d -s claude_rean "bash tools/rean_runs.sh"; tmux ls | grep claude_rean'
for i in $(seq 1 60); do
  bash mars_cmd.sh 'grep -q REAN_DONE claude_stab/speed/rean.txt 2>/dev/null' && break; sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/rean.txt' > rean.txt
grep -c . rean.txt; tail -1 rean.txt
