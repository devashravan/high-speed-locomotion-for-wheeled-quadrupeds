#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; tmux has-session -t =claude_c1chain 2>/dev/null && echo "chain already running" || tmux new -d -s claude_c1chain "bash tools/c1t_chain.sh > speed/c1t_chain.txt 2>&1"; sleep 90; cat speed/c1t_chain.txt; grep -a "Learning iteration" c1ta.log | tail -1'
