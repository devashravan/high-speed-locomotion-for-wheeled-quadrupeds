#!/usr/bin/env bash
# Local chain for e10 (wheel bound only, no trims): wait for the training, screen (dash + duty), sprint-turn check,
# then the noisy battery x3 + obstacle gap on its last checkpoint. One evaluator batch at a time.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 150); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
L=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e10/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_JOBS=14 bash e_screen.sh e10 1650 $L > night_es_e10.txt 2>&1; cat night_es_e10.txt
bash e_yaw.sh e10 e6_2000=pkg_e6_2000_c70 e10_$L=pkg_e10_${L}_c70
bash gate_chain.sh start e10_$L=pkg_e10_${L}_c70
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch e10_$L > night_d12_e10.txt 2>&1; cat night_d12_e10.txt
echo "STEP13_DONE e10 $L"
