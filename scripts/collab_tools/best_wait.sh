#!/usr/bin/env bash
# wait up to N x 30 s for the best-pick gates, then show where they are
cd $HOME/claude_stab
for i in $(seq 1 ${1:-16}); do
  grep -q BEST_PICK_DONE speed/best_pick.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; cat speed/best_pick.txt
for L in a1e_919 a1d_820; do
  F=speed/gate_final_${L}_c70.txt
  [ -f $F ] && echo "$L: $(wc -l < $F) lines; last section: $(grep '^===' $F | tail -1)"
done
df -h / | tail -1 | awk '{print "free " $4}'; free -g | sed -n 2p
