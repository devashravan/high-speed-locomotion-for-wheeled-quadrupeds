#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc1.py c1_go.sh c1p_screen.sh c1p_sum.py c1p_watch.sh c1_tb.py
bash mars_cmd.sh 'cd claude_stab; rm -f c1p1smoke.log; bash tools/c1_go.sh probesmoke 2>&1 | grep -v "already patched"; for i in $(seq 1 30); do tmux has-session -t =claude_c1 2>/dev/null || break; sleep 10; done; grep -a -A25 Traceback c1p1smoke.log | head -50; grep -a "^start\|exit" c1p1smoke.log; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c1p1smoke | tail -1); ~/venvs/dhav/bin/python tools/c1_tb.py $R 2>&1 | grep "c1_bars\|b1_lag\|ALL/lag\|row_\|Loss/b1_bc\|terrain_levels/mean\|time_share/[a-z_]*/loaded"'
