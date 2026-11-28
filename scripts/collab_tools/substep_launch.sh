#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh substep_ana.py substep_runs.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; echo evals $(pgrep -fc eval_scenario); tmux new -d -s claude_substep "bash tools/substep_runs.sh"; tmux ls | grep claude_sub'
for i in $(seq 1 40); do
  bash mars_cmd.sh 'grep -q SUBSTEP_DONE claude_stab/speed/substep_ana.txt 2>/dev/null' && break; sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/substep_ana.txt' > substep_ana.txt
grep -c . substep_ana.txt; tail -1 substep_ana.txt
