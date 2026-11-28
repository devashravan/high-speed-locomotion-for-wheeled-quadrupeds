#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc1.py c1_go.sh c1p_watch.sh c1t_chain.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; rm -f c1tsmoke.log; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1tsmoke; XT_C1_UPDATES=4 bash tools/c1_go.sh trialsmoke 2>&1 | grep -v "already patched"; for i in $(seq 1 30); do tmux has-session -t =claude_c1 2>/dev/null || break; sleep 10; done; grep -a -A25 Traceback c1tsmoke.log | head -40; grep -a "^start\|exit\|c1_support  \|c1_margin  " c1tsmoke.log | head -8; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1tsmoke | tail -1); ~/venvs/dhav/bin/python tools/c1_tb.py $R c1_trial 2>&1; ~/venvs/dhav/bin/python tools/c1_tb.py $R Episode_Reward/c1_ 2>&1'
