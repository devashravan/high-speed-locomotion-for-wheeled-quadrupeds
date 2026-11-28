#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
for i in $(seq 1 30); do
  bash mars_cmd.sh 'grep -q CORNER_DONE claude_stab/speed/corner_tq.txt 2>/dev/null' && break; sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/corner_tq.txt' > corner_tq.txt
grep -c . corner_tq.txt; tail -1 corner_tq.txt
