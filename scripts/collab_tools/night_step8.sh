#!/usr/bin/env bash
# Local chain (one evaluator batch at a time; never start a 14-16 worker batch while a battery is between seeds):
# wait for e6 (GPU) and for the battery slot, screen e6, then the full Objective D screen (tracking sweep, turns,
# delays, posture) for the safe candidate e2 @1687 against the references.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 150); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch e5_2015 > night_d12_e5.txt 2>&1; cat night_d12_e5.txt
LAST=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e6/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_JOBS=14 bash e_screen.sh e6 2000 $LAST > night_es_e6.txt 2>&1; cat night_es_e6.txt
echo "E6_SCREEN_DONE $LAST"
