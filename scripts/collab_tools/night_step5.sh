#!/usr/bin/env bash
# Local chain: wait for e3 to finish, screen its checkpoints beside the running battery (5 dash workers, total
# evaluator processes kept <= 17), fetch the training series.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
bash mars_cmd.sh 'cd claude_stab; grep -a "^e3 exit" e3.log; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; pgrep -fc "eval_scenario_dhav1w[.]py"'
LAST=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e3/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1')
XT_NOWAIT=1 XT_JOBS=5 bash e_screen.sh e3 1780 $LAST > night_es_e3.txt 2>&1; cat night_es_e3.txt
bash e_peek.sh e3 30 > night_e3_series.txt 2>&1
