#!/usr/bin/env bash
# Local: wait until the Mars c_diag table is done, then copy it to collab/tools/cdiag_table.txt.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 90); do
  if bash mars_cmd.sh 'grep -q CDIAG_DONE claude_stab/speed/cdiag_b1d_1076/table.txt 2>/dev/null'; then
    bash mars_cmd.sh 'cat claude_stab/speed/cdiag_b1d_1076/table.txt' > cdiag_table.txt; echo CDIAG_COPIED; exit 0
  fi
  echo "$(date +%H:%M) runs done: $(bash mars_cmd.sh 'ls claude_stab/speed/cdiag_b1d_1076/*/metrics.json 2>/dev/null | wc -l')"
  sleep 60
done
