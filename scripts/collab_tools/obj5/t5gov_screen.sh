#!/usr/bin/env bash
# Laptop (4 Dec): price the combined teacher = T5 (speed-consistent view, t4teach.py mode 2) + near-top wheel governor
# (wcap.py alpha 0.90 above 29 rad/s). Dash W 34 / 30 / 26 (seeds 0-1) + physics-step log W 34 seeds 0-1 (motor rules,
# launch). Reference: T5 alone 17.15 / 17.89 / 18.74 s.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
for W in 34 30 26; do
  mkdir -p pk/t5g_w$W; cp pk/id/deploy.yaml pk/t5g_w$W/
  "$PY" -W ignore wcap.py pk/t5_w$W/final.pt pk/t5g_w$W/final.pt 0.90 0 29 > /dev/null
done
export Z5_JOBS=2
for W in 34 30 26; do Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "t5g_w$W=$P/t5g_w$W" 0-1 $W; done
"$PY" z5_partial.py t5_w34 t5_w30 t5_w26 t5g_w34 t5g_w30 t5g_w26
source rt_run.sh
run subon t5_w34 34 0 0 & run subon t5g_w34 34 0 0; wait
run subon t5g_w34 34 0 1
"$PY" rt_rules.py x5500 t5_w34 t5g_w34 -- 34 0
"$PY" launch.py 34 0 x5500 t5_w34 t5g_w34
"$PY" knee_split.py
echo T5G_DONE
