#!/usr/bin/env bash
# Obstacle wheel gap, paired (the team lead's wheels-never-closer rule): battery group E (18 obstacle / terrain cases) with
# obs noise at noise seeds 0-2 for each named policy, then the same-side wheel-centre minimum (FK, wheel_gap.py) per
# case and seed. One stance-gate run is too noisy to judge (b1d_1076 179.9, d2b@1240 170.3 on single runs).
# Runs on Mars. Usage: d8_egap.sh <label>=<jit> [...]   Out: speed/d8_egap.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/d8_egap.txt; : > $OUT
while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done
for a in "$@"; do
  L=${a%%=*}; J=${a#*=}
  for ns in 0 1 2; do
    T=egap_${L}_n$ns
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh $T $J 10 E > /dev/null 2>&1
    D=$H/speed/deva_sweep/${T}_measured
    echo "$L seed $ns: $($PY tools/sweep93.py speed/deva_sweep ${T}_measured | head -1)" >> $OUT
    $PY tools/wheel_gap.py $H/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml $D/E/* 2>/dev/null \
      | awk -v l="$L" -v s="$ns" '{for(i=1;i<=NF;i++) if($i=="min") print "GAP", l, s, "case" NR, $(i+1)}' >> $OUT
  done
done
echo "######## summary: per policy, the minimum over cases per seed, and the 3 smallest (case, seed) values" >> $OUT
for a in "$@"; do
  L=${a%%=*}
  grep "^GAP $L " $OUT | awk '{m[$3]=(m[$3]==""||$5<m[$3])?$5:m[$3]} END{printf "%s  min per seed:", "'"$L"'"; for(s in m) printf " n%s %.1f", s, m[s]; printf "\n"}' >> $OUT
  grep "^GAP $L " $OUT | sort -k5 -n | head -3 | awk '{printf "    %s n%s %.1f mm\n", $4, $3, $5}' >> $OUT
  grep "^GAP $L " $OUT | sort -k5 -n | awk '{v[NR]=$5} END{if(NR) printf "    over all %d (case, seed) runs: min %.1f  5th lowest %.1f  median %.1f  below 180 mm: ", NR, v[1], v[5], v[int((NR+1)/2)]; n=0; for(i=1;i<=NR;i++) if(v[i]<180) n++; print n}' >> $OUT
done
echo "D8_DONE $(date +%H:%M)" >> $OUT
