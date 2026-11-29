#!/usr/bin/env bash
# Local: READ-ONLY. How well did run s3a copy its teacher? The logged label errors (action units, legs) on the teacher
# rows / the whole high band / the other rows, every 10th update, plus the KL and the BC-to-PPO gradient ratio.
# -> tools/ub_s3_series.txt
cd "D:/inter iit/collab/tools"
R=${1:-s3a}
bash ub_cmd.sh 'cd $HOME/claude_stab; for k in d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_rmse_pband_legs d2_rmse_sprint_legs d2_rmse_rest_legs d2_rmse_turn_legs mean_kl kl_ppo jbc_grad_ratio "Mean reward" "Mean episode length"; do printf "%-24s" "$k"; grep -a "$k" '$R'.log | awk "NR % 10 == 1 || 0" | sed "s/.*: *//" | tr "\n" " " | cut -c1-150; echo; done' > ub_s3_series.txt 2>&1
cat ub_s3_series.txt
