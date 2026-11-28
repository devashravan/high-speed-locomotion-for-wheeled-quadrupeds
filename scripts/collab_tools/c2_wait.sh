#!/usr/bin/env bash
# Wait until the claude_c2 tmux session (training && screen) has ended, then fetch the training series and the screen.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 120); do
  bash mars_cmd.sh 'tmux has-session -t =claude_c2 2>/dev/null' || break
  sleep 30
done
bash mars_cmd.sh 'cd claude_stab; grep -a "^c2a exit" c2a.log; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2a | tail -1); echo "run dir $R"; ls $R | grep -c jit; ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Loss/w2a_beta Loss/c2_gate_frac Loss/c2_shift_learned_gated Loss/c2_shift_learned_ungated Loss/c2_bc_gated Loss/c2_bc_ungated Loss/c2_la_check 2>&1 | awk "NR==1 || NR%8==2"; cat speed/c2_c2a.txt; df -h / | tail -1' > c2_results2.txt 2>&1
grep -c . c2_results2.txt; tail -3 c2_results2.txt
