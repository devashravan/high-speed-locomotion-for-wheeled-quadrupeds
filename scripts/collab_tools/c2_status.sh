#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; date; grep -a "^c2a exit" c2a.log; grep -a "Learning iteration" c2a.log | tail -1; tmux ls 2>&1 | grep claude; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2a | tail -1); echo $R; ls $R | grep -c jit; echo "screen runs done: $(ls speed/c2/$(basename $R)/*/*/metrics.json 2>/dev/null | wc -l) of 396"; echo "evaluators: $(pgrep -fc eval_scenario)"; tail -2 speed/c2_c2a.txt; df -h / | tail -1'
