#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; grep -a -B2 -A75 "Active Reward Terms" c1p1.log | head -80; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1p1 | tail -1); ~/venvs/dhav/bin/python tools/c1_tb.py $R Episode_Reward 2>&1 | sort -k3 -g | head -70' > q_rew.txt 2>&1
wc -l q_rew.txt
