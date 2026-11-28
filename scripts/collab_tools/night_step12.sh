#!/usr/bin/env bash
# Local chain: wait for e9 (GPU) and the e8 battery, fetch the e8 battery, screen e9 (dash + duty), sprint-turn check,
# then the noisy battery x3 + obstacle gap on e9's last checkpoint. One evaluator batch at a time.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 150); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 20; done
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch e8_2099 > night_d12_e8.txt 2>&1; cat night_d12_e8.txt
L9=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e9/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_JOBS=14 bash e_screen.sh e9 2200 $L9 > night_es_e9.txt 2>&1; cat night_es_e9.txt
bash e_yaw.sh e9 e8_2099=pkg_e8_2099_c70 e9_2200=pkg_e9_2200_c70 e9_$L9=pkg_e9_${L9}_c70
bash gate_chain.sh start e9_$L9=pkg_e9_${L9}_c70
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh fetch e9_$L9 > night_d12_e9.txt 2>&1; cat night_d12_e9.txt
echo "STEP12_DONE e9 $L9"
