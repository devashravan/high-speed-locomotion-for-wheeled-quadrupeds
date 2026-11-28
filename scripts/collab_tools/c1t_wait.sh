#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
for i in $(seq 1 90); do
  bash mars_cmd.sh 'grep -q "C1T_CHAIN_ALL_DONE\|C1T_CHAIN_FAIL" claude_stab/speed/c1t_chain.txt 2>/dev/null' && break
  sleep 40
done
bash mars_cmd.sh 'cd claude_stab; cat speed/c1t_chain.txt | grep C1T; for R in c1ta c1tb; do echo "################ $R"; grep -a "^$R exit" $R.log; cat speed/c1p_$R.txt; D=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$R | tail -1); ~/venvs/dhav/bin/python tools/c1_tb_series.py $D Curriculum/c1_bars_case/cFL/success_rate Curriculum/c1_bars_case/c0/success_rate Curriculum/c1_trial/cFL_contact_share_RR Curriculum/c1_trial/cFL_contact_share_FL Curriculum/c1_trial/support_cost Curriculum/c1_trial/margin_cost Curriculum/c1_bars_case/cFL/calfhip_frac 2>&1 | awk "NR==1 || NR%10==2"; done' > c1t_results.txt 2>&1
cat c1t_results.txt | head -5
