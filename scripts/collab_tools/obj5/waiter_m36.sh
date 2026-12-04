#!/usr/bin/env bash
# Laptop: m36 @<it> decision: Mars gate battery + reference blk10c4 of m35 @6698 + laptop motor rules; prints m36_gates.py.
IT=${1:-6797}
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
n=0
until ssh -i "$K" $M "grep -q M36_C${IT}_EXIT claude_stab/obj5/m36_c$IT.log && grep -q REF_EXIT claude_stab/obj5/ref6698.log" 2>/dev/null; do
  sleep 60; n=$((n + 1))
  [ $((n % 8)) = 0 ] && echo "--- $(date +%H:%M) $(ssh -i "$K" $M 'tr "\r" "\n" < claude_stab/m16p/m36.log | grep -a "Learning iteration\|TRAIN_EXIT" | tail -1 | grep -o "[0-9]*/[0-9]*\|TRAIN_EXIT.*"; tail -1 claude_stab/obj5/m36_c'$IT'.log 2>/dev/null | cut -c1-60') rules $(grep -c '^done' m36_rules$IT.txt 2>/dev/null)/10"
done
scp -q -i "$K" $M:claude_stab/obj5/zero5_m36_$IT.json $M:claude_stab/obj5/zero5_ref_m35_6698.json .
"$PYV" -c "import json; json.dump(json.load(open('zero5_m35_6698.json')) + json.load(open('zero5_ref_m35_6698.json')), open('zero5_m35_6698x.json', 'w'))"
echo "=== GATES m36 @$IT $(date +%H:%M)"; "$PYV" m36_gates.py $IT m35_6698x
until grep -q "M36R_${IT}_DONE" m36_rules$IT.txt 2>/dev/null; do sleep 30; done
echo "=== MOTOR RULES m36 @$IT"; grep -v "^done " m36_rules$IT.txt
echo M36_WAITER_DONE
