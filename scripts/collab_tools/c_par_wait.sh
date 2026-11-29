#!/usr/bin/env bash
# Local: wait for both c_par tables (a1e_919, arpit_8800), copy them to collab/tools/cpar_<label>.txt.
cd "D:/inter iit/collab/tools"
for i in $(seq 1 60); do
  if bash mars_cmd.sh 'grep -q CPAR_DONE claude_stab/speed/cdiag_arpit_8800/table.txt 2>/dev/null'; then
    for L in a1e_919 arpit_8800; do bash mars_cmd.sh "cat claude_stab/speed/cdiag_$L/table.txt" > cpar_$L.txt; done
    echo CPAR_COPIED; exit 0
  fi
  echo "$(date +%H:%M) 919 $(bash mars_cmd.sh 'ls claude_stab/speed/cdiag_a1e_919/*/metrics.json 2>/dev/null | wc -l') teammate B $(bash mars_cmd.sh 'ls claude_stab/speed/cdiag_arpit_8800/*/metrics.json 2>/dev/null | wc -l')"
  sleep 60
done
