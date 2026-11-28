#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh c1_tb_series.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1 | tail -1); ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Episode_Termination/b1_contact Episode_Termination/c1_calf_hip Curriculum/c1_calf_hip_terminations Curriculum/b1b_stats/b1b_contact_terms Episode_Termination/fell_over Curriculum/c1_bars/high/success_rate "Train/mean_reward" 2>&1 | head -60' > c1_series.txt 2>&1
cat c1_series.txt
