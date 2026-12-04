#!/usr/bin/env bash
# Laptop, gear-3 first sweep (open loop, m36b pattern, no feedback), W 34, 0 ms, seed 1:
#  family A (left-right alternate as now, FR 0.5, RR = RL + 0.5): RL lag behind FL in {0.70, 0.45, 0.35, 0.25, 0.15}
#  family B (pairs in step, FR 0, RR = RL): RL in {0.50, 0.25}
# plus the base pattern at 20 ms (a0 at L 20) and base seed 2.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { "$PY" g3_mk.py g3/$1.json g3/m36b_w34.json fb=none v_on=6.1 t0=5 "${@:2}" > /dev/null; }
for L in 0.70 0.45 0.35 0.25 0.15; do
  R=$("$PY" -c "print(round(($L + 0.5) % 1.0, 3))")
  mk lagA_$L off_RL=$L off_RR=$R
done
mk lagB_0.50 off_FR=0.0 off_RL=0.5 off_RR=0.5
mk lagB_0.25 off_FR=0.0 off_RL=0.25 off_RR=0.25
J=(lagA_0.70 lagA_0.45 lagA_0.35 lagA_0.25 lagA_0.15 lagB_0.50 lagB_0.25)
for ((i = 0; i < ${#J[@]}; i += 2)); do
  bash g3_try.sh ${J[$i]} 34 0 1 > /dev/null &
  [ -n "${J[$((i + 1))]}" ] && bash g3_try.sh ${J[$((i + 1))]} 34 0 1 > /dev/null &
  wait
done
bash g3_try.sh a0 34 20 1 > /dev/null & bash g3_try.sh a0 34 0 2 > /dev/null & wait
"$PY" g3_sum.py rt_runs/g3_a0/subon_w34_l0_s1 rt_runs/g3_a0/subon_w34_l0_s2 rt_runs/g3_a0/subon_w34_l20_s1 $(for j in "${J[@]}"; do echo rt_runs/g3_$j/subon_w34_l0_s1; done)
echo G3_LAG1_DONE
