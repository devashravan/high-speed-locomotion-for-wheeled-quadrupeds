#!/usr/bin/env bash
# Local: short look at run s3b on ub while it trains (read-only): last update, copy diagnostics, label errors.
cd "D:/inter iit/collab/tools"
RN=${1:-s3b}
bash ub_cmd.sh "cd \$HOME/claude_stab; squeue -h -u \$(id -un) -o '%.8i %.2t %.8M'; grep -a 'Learning iteration' $RN.log | tail -1; for k in s3_copy_rear_knee s3_copy_front_knee s3_copy_rear_thigh s3_rk_rmse_fast s3_rk_rmse_mid s3_rk_rmse_slow d2_rmse_pteach_legs d2_rmse_rest_legs d2_rmse_turn_legs jbc_grad_ratio kl_ppo; do echo \"\$k: \$(grep -a \"\$k\" $RN.log | awk '{print \$NF}' | awk 'NR%10==1' | tr '\n' ' ' | cut -c1-110)\"; done; grep -a ' exit [0-9]\|Traceback' $RN.log | tail -2"
echo PEEK_DONE
