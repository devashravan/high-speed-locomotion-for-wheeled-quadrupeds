#!/usr/bin/env bash
# Local chain: wait for e5 to finish, screen its checkpoints (dash + duty) beside the batteries, then run the noisy
# battery x3 + obstacle gap on its last checkpoint as soon as the battery slot is free.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 150); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
bash mars_cmd.sh 'cd claude_stab; grep -a "^e5 exit" e5.log; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
LAST=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e5/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_NOWAIT=1 XT_JOBS=5 bash e_screen.sh e5 1940 $LAST > night_es_e5.txt 2>&1; cat night_es_e5.txt
bash e_peek.sh e5 30 > night_e5_series.txt 2>&1
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh start e5_$LAST=pkg_e5_${LAST}_c70
echo "E5_BATTERY_STARTED $LAST"
