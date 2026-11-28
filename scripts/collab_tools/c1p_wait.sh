#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
for i in $(seq 1 60); do
  bash mars_cmd.sh 'grep -q "C1P_WATCH_DONE\|C1P_WATCH_FAIL" claude_stab/speed/c1p_c1p1.txt 2>/dev/null' && break
  sleep 45
done
bash mars_cmd.sh 'cd claude_stab; grep -a "^c1p1 exit" c1p1.log; cat speed/c1p_c1p1.txt' > c1p_screen_table.txt 2>&1
cat c1p_screen_table.txt
