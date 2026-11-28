#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; ls speed/c1s_b1d_1076 | head -5; ls speed/c1s_b1d_1076 | wc -l; tail -3 $(ls speed/c1s_b1d_1076/*.log | head -1); grep -a -i "warn\|error\|c1_\|b1_contact\|calf" c1smoke.log | grep -v Episode_Reward | head -30'
bash mars_cmd.sh 'cd claude_stab; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1smoke | tail -1); ls $R; ~/venvs/dhav/bin/python tools/c1_tb.py $R'
