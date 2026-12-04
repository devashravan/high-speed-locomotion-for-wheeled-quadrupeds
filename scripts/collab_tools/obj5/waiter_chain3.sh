#!/usr/bin/env bash
# Laptop: follow the Mars chain3 (A blocks-10 command screen, R uneven 8 cm, B teacher variants, C m35 @6698 gates) and the
# laptop motor rules of 6698; print each report as it lands.
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
seen=""
pull() { scp -q -i "$K" "$M:claude_stab/obj5/zero5_$1.json" . 2>/dev/null; }
while true; do
  st=$(ssh -i "$K" -o ConnectTimeout=10 $M "grep -o '[ARBC]_DONE' claude_stab/obj5/chain3.log | tr '\n' ' '" 2>/dev/null)
  for s in A R B; do
    if [[ "$st" == *"${s}_DONE"* && "$seen" != *"$s"* ]]; then
      for l in bc_m34 bc_m35 bc_rt3q10 bc_rt3d10 bc_rt3d15 bc_rt3d20 r8_rt3q10 r8_m35 r8_m34 r8_m26 da_rt3d10 da_rt3d15 da_rt3d20; do pull $l; done
      echo "=== after $s $(date +%H:%M)"; "$PYV" s2_report.py; seen="$seen$s"
    fi
  done
  if [[ "$st" == *"C_DONE"* ]]; then
    pull m35_6698; echo "=== GATES m35 @6698 $(date +%H:%M)"; "$PYV" m35_gates.py 6698; break
  fi
  sleep 60
done
until grep -q M35R_6698_DONE m35_rules6698.txt 2>/dev/null; do sleep 30; done
echo "=== MOTOR RULES m35 @6698"; grep -v "^done " m35_rules6698.txt
echo CHAIN3_WAITER_DONE
