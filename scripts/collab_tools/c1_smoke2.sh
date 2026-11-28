#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc1.py c1_go.sh c1_screen.sh c1_sum.py c1_watch.sh
bash mars_cmd.sh 'cd claude_stab; rm -f c1smoke.log; bash tools/c1_go.sh smoke 2>&1 | grep -v "already patched"; for i in $(seq 1 30); do tmux has-session -t =claude_c1 2>/dev/null || break; sleep 10; done; grep -a -A25 Traceback c1smoke.log | head -50; grep -a "replacing\|Learning iteration\|exit" c1smoke.log | tail -5; grep -c "Objective C1:" xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py; grep -c "_c1_b1_contact" xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py'
