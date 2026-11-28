#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh offset_wrap.py ow_runs.sh ow_sum.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; uptime; tmux has-session -t =ow 2>/dev/null && echo "already running" || tmux new -d -s ow "bash tools/ow_runs.sh 40"; for i in $(seq 1 90); do grep -q "OW_DONE\|WRAP_FAIL" speed/ow.txt 2>/dev/null && break; tmux has-session -t =ow 2>/dev/null || break; sleep 10; done; cat speed/ow.txt' > ow.txt 2>&1
cat ow.txt
