#!/usr/bin/env bash
# wait for the gates + mid test, then print the compact comparison
cd $HOME/claude_stab
for i in $(seq 1 ${1:-16}); do
  grep -q MID_DONE speed/a1_mid.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M
for L in a1e_919_c70 a1d_820_c70 a1d_830_c70 a1d_840_c70 ys3c70; do
  F=speed/gate_final_$L.txt; [ -f $F ] || continue
  echo "##### $L"
  grep -E "^stance (s1|s3) noisy (n=10|min)|^stance E" $F | cut -c1-140
  grep -A3 "^=== .* launch" $F | tail -1
  grep -A4 "battery seed" $F | grep -v "^==="
done
echo "##### mid"; cat speed/a1_mid.txt
df -h / | tail -1 | awk '{print "free " $4}'
