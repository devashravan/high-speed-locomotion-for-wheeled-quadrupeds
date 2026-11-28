#!/usr/bin/env bash
cd $HOME/claude_stab; RN=$1
for i in $(seq 1 ${2:-40}); do
  grep -q B2_WATCH_DONE speed/b2_$RN.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; grep -a "$RN exit" $RN.log; grep -a -A12 Traceback $RN.log | head -20
cat speed/b2_$RN.txt
df -h / | tail -1
