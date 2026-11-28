#!/usr/bin/env bash
# Local chain: wait for the e2 training to end, screen its checkpoints (candidate A), then wrapper batch w6.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
bash mars_cmd.sh 'cd claude_stab; grep -a "^e2 exit" e2.log; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e2/ | grep jit | tail -4 | tr "\n" " "; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
LAST=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e2/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1')
XT_JOBS=14 bash e_screen.sh e2 1620 1660 $LAST > night_es_e2.txt 2>&1; cat night_es_e2.txt
bash e_peek.sh e2 30 > night_e2_series.txt 2>&1
bash ws_w6.sh
