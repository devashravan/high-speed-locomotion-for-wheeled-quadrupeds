#!/usr/bin/env bash
# Laptop (4 Dec, team lead: "Yes, plan it"): wheel governor on model_5500 (wcap.py), physics-step logs at W 34, 0 ms,
# seeds 0-2 -> speed, wheel / leg duty (rt_rules.py), launch (launch.py), against model_5500 alone and m26 @6050.
#   xc94   : wheel drive request <= 0.94 x DC limit (never reaches the 95 % line)
#   xc90   : <= 0.90 x
#   xc94w35: <= 0.94 x and wheel target <= 35 rad/s
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
for v in "xc94 0.94 0" "xc90 0.90 0" "xc94w35 0.94 35"; do
  set -- $v; mkdir -p pk/$1; cp pk/x5500/deploy.yaml pk/$1/
  "$PY" -W ignore wcap.py pk/x5500/final.pt pk/$1/final.pt $2 $3
done
source rt_run.sh
for s in 0 1 2; do run subon xc94 34 0 $s & run subon xc90 34 0 $s; wait; done
run subon xc94w35 34 0 0 & run subon xc94w35 34 0 1; wait
run subon xc94w35 34 0 2
"$PY" rt_rules.py m26 x5500 xc94 xc90 xc94w35 -- 34 0
"$PY" launch.py 34 0 m26 x5500 xc94 xc90 xc94w35
"$PY" gl_metrics.py m26 x5500 xc94 xc90 xc94w35
echo WCAP_DONE
