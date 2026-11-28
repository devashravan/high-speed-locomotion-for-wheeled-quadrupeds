#!/usr/bin/env bash
# Local: which of my tmux sessions and evaluator processes are alive on Mars, and the free disk. -> tools/mars_tm.txt
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'tmux ls 2>/dev/null | grep "^claude_"; echo "evaluators: $(pgrep -fc "eval_(scenario|policy)_dhav1w")"; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; date +%H:%M' > mars_tm.txt 2>&1
cat mars_tm.txt
