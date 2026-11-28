#!/usr/bin/env bash
cd $HOME/claude_stab; RN=$1
for i in $(seq 1 ${2:-50}); do
  grep -q B3_WATCH_DONE speed/b3_$RN.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; head -1 $RN.log; grep -a "$RN exit" $RN.log; grep -a -A12 Traceback $RN.log | head -16
grep -a "b1b_contact_terms\|b1_contact_fail" $RN.log | awk 'NR%40==1' | head -12
cat speed/b3_$RN.txt
