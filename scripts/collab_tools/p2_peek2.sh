#!/usr/bin/env bash
# Local: progress of the p2 full check on Mars (obstacle group lines so far, running sessions, battery lines so far).
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; date +%H:%M; tmux ls 2>/dev/null | grep claude_ | cut -c1-30; grep -a "measured" speed/egj_p2.txt 2>/dev/null | cut -c1-44; for f in speed/d12_p2_2239.txt speed/d12_p2_2160.txt; do [ -f $f ] && { echo "== $f"; grep -a "measured\|over all\|selfcol" $f | cut -c1-110; }; done; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
