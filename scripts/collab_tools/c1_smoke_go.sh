#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; bash tools/c1_go.sh smoke; sleep 150; tmux ls | grep claude; grep -a -A25 Traceback c1smoke.log | head -60; grep -a "Learning iteration\|C1\|patched\|already" c1smoke.log | tail -12; tail -5 c1smoke.log'
