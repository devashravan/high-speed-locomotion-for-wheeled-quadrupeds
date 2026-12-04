#!/usr/bin/env bash
# Laptop: one waiter for the m35 @<it> checks. Prints "armed", then a line every 10 min with training progress, then the
# Mars gate report when M35_C<it>_EXIT appears and the laptop motor-rule summary when M35R_<it>_DONE appears.
IT=$1
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
g=0; r=0; n=0
while [ $g = 0 ] || [ $r = 0 ]; do
  if [ $g = 0 ] && ssh -i "$K" -o ConnectTimeout=10 $M "grep -q M35_C${IT}_EXIT claude_stab/obj5/m35_c$IT.log" 2>/dev/null; then
    scp -q -i "$K" $M:claude_stab/obj5/zero5_m35_$IT.json .
    echo "=== GATES m35 @$IT $(date +%H:%M)"; "$PYV" m35_gates.py $IT; g=1
  fi
  if [ $r = 0 ] && grep -q "M35R_${IT}_DONE" m35_rules$IT.txt 2>/dev/null; then
    echo "=== MOTOR RULES m35 @$IT $(date +%H:%M)"; grep -v "^done " m35_rules$IT.txt; r=1
  fi
  sleep 60; n=$((n + 1))
  if [ $((n % 10)) = 0 ]; then
    echo "--- $(date +%H:%M) $(ssh -i "$K" $M 'tr "\r" "\n" < claude_stab/m16p/m35.log | grep -a "Learning iteration" | tail -1 | grep -o "[0-9]*/[0-9]*"; tail -1 claude_stab/obj5/m35_c'$IT'.log 2>/dev/null | cut -c1-80') rules: $(grep -c '^done' m35_rules$IT.txt 2>/dev/null)/10"
  fi
done
echo WAITER_DONE
