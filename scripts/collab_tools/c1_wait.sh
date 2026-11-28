#!/usr/bin/env bash
# Wait for C1 training to end, print its C1 / contact / level metrics, then wait for the checkpoint screen.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 30); do
  bash mars_cmd.sh 'grep -aq "^c1 exit" claude_stab/c1.log' && break; sleep 30
done
bash mars_cmd.sh 'cd claude_stab; grep -a "^c1 exit" c1.log; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1 | tail -1); ls $R | grep jit; ~/venvs/dhav/bin/python tools/c1_tb.py $R 2>&1 | grep -v "c1_episodes\|c1_time_share/[a-z_]*/lag\|row_mean\|fall_frac_occ\|b1b_lag\|b1b_.._.._frac"' > c1_train_metrics.txt 2>&1
cat c1_train_metrics.txt | head -120
for i in $(seq 1 80); do
  if bash mars_cmd.sh 'grep -q "C1_WATCH_DONE\|C1_WATCH_FAIL" claude_stab/speed/c1_c1.txt 2>/dev/null'; then break; fi
  echo "$(date +%H:%M) $(bash mars_cmd.sh 'ls -d claude_stab/speed/c1s_*_c1_* 2>/dev/null | wc -l') ckpt dirs, $(bash mars_cmd.sh 'pgrep -fc eval_scenario') evals"
  sleep 60
done
bash mars_cmd.sh 'cat claude_stab/speed/c1_c1.txt' > c1_screen_table.txt; cat c1_screen_table.txt
