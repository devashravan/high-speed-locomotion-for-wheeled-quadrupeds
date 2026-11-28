#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh ow_runs3.sh ow_sum.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =ow 2>/dev/null && echo "already running" || tmux new -d -s ow "bash tools/ow_runs3.sh"; for i in $(seq 1 90); do grep -q OW3_DONE speed/ow3.txt 2>/dev/null && break; tmux has-session -t =ow 2>/dev/null || break; sleep 10; done; cat speed/ow3.txt' > ow4.txt 2>&1
cat ow4.txt
