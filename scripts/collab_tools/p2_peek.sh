#!/usr/bin/env bash
# Local: where is the p2 smoke / run on Mars? tmux sessions, last log lines, iteration count, free disk.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; date +%H:%M; tmux ls 2>/dev/null | grep claude_ || echo "no claude_ tmux"; for f in d2smoke.log p2.log; do [ -f $f ] && { echo "== $f: $(grep -ac "Learning iteration" $f) iterations"; grep -a "exit\|Traceback\|Error\|TrackBCPPO" $f | tail -4 | cut -c1-220; tail -2 $f | cut -c1-200; }; done; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
