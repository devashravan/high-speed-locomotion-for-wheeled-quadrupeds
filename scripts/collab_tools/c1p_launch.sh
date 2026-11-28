#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh c1_go.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; free -g | sed -n 2p; echo evals $(pgrep -fc eval_scenario); bash tools/c1_go.sh probe 2>&1 | grep -v "already patched"; sleep 150; grep -a -A25 Traceback c1p1.log | head -30; grep -a "restored\|WARN\] terrain" c1p1.log | head -4; grep -a "Learning iteration\|ETA" c1p1.log | tail -2'
