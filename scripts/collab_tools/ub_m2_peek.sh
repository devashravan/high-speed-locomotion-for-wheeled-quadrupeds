#!/usr/bin/env bash
# Local, read-only: how run m2a is going on ub. One row per quantity, every 20th update.
cd "D:/inter iit/collab/tools"
RN=${1:-m2a}
bash ub_cmd.sh "cd \$HOME/claude_stab; squeue -h -u \$(id -un) -o '%.8i %.2t %.8M'; grep -a 'Learning iteration' $RN.log | tail -1; for k in m2_dash_vx_flip m2_dash_vx_plateau m2_gap_under205_share_flip m2_gap_under205_share_plateau m2_knee_over11_share m2_rec_vx m2_line_abs_wz b1b_contact_terms d2_rmse_pteach_legs d2_rmse_plaunch_legs d2_rmse_stand_legs kl_ppo; do echo \"\$k: \$(grep -a \"\$k:\\| \$k loss:\" $RN.log | awk '{print \$NF}' | awk 'NR%20==1' | tr '\n' ' ' | cut -c1-130)\"; done; grep -a ' exit [0-9]\|Traceback' $RN.log | tail -2"
echo PEEK_DONE
