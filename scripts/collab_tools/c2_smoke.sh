#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc2.py c2_go.sh c2_watch.sh ow_sum.py c1_tb.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; rm -f c2smoke.log; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2smoke; bash tools/c2_go.sh smoke 2>&1 | grep -v "already patched"; for i in $(seq 1 40); do tmux has-session -t =claude_c2 2>/dev/null || break; sleep 10; done; grep -a -A30 Traceback c2smoke.log | head -45; grep -a "^start\|exit\|FrontShiftBCPPO\|Learning iteration\|c2_\|w2a_" c2smoke.log | tail -40'
