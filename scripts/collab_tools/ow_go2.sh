#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh offset_wrap.py ow_runs2.sh ow_sum.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; uptime; tmux has-session -t =ow 2>/dev/null && echo "already running" || tmux new -d -s ow "bash tools/ow_runs2.sh 48"; for i in $(seq 1 120); do grep -q "OW2_DONE\|WRAP_FAIL" speed/ow2.txt 2>/dev/null && break; tmux has-session -t =ow 2>/dev/null || break; sleep 10; done; cat speed/ow2.txt' > ow2.txt 2>&1
grep -c . ow2.txt; tail -1 ow2.txt
