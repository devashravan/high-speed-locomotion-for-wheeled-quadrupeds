#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc1.py c1_go.sh c1_screen.sh c1_sum.py c1_watch.sh
bash mars_cmd.sh 'cd claude_stab; free -g | sed -n 2p; echo evals $(pgrep -fc eval_scenario); bash tools/c1_go.sh 2>&1 | grep -v "already patched"; sleep 120; tmux ls | grep claude; grep -a -A25 Traceback c1.log | head -40; grep -a "restored\|WARN\] terrain" c1.log | head; grep -a "Learning iteration\|Iteration time\|ETA" c1.log | tail -3'
