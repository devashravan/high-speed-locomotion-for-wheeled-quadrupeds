#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
for i in $(seq 1 40); do
  if bash mars_cmd.sh 'grep -q CAP80_DONE claude_stab/speed/cap80_1076.txt 2>/dev/null'; then
    bash mars_cmd.sh 'cat claude_stab/speed/cap80_1076.txt' > cap80_1076.txt; cat cap80_1076.txt; exit 0
  fi
  echo "$(date +%H:%M) $(bash mars_cmd.sh 'ls claude_stab/speed/cap80_1076/*/metrics.json 2>/dev/null | wc -l')/18"
  sleep 45
done
