#!/usr/bin/env bash
cd $HOME/claude_stab
for i in $(seq 1 ${1:-18}); do
  grep -q B1_WATCH_DONE speed/b1_b1b.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; grep -a "b1b exit" b1b.log
echo "--- training: contact terminations per log (first, middle, last iterations)"
grep -a "b1b_contact_terms\|b1b_lag6_frac\|b1_contact_fail\|Mean episode length\|jbc_rmse_non_legs" b1b.log | awk 'NR<=5 || NR%50<5' | tail -40
echo "--- tests"; cat speed/b1_b1b.txt 2>/dev/null | grep -v "^0\.\|^-" | head -60
