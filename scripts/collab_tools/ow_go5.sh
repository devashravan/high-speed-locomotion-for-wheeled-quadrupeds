#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh ow_runs5.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =ow 2>/dev/null && echo "already running" || tmux new -d -s ow "bash tools/ow_runs5.sh"; for i in $(seq 1 90); do grep -q OW5_DONE speed/ow5.txt 2>/dev/null && break; tmux has-session -t =ow 2>/dev/null || break; sleep 10; done; cat speed/ow5.txt' > ow5.txt 2>&1
cat ow5.txt
