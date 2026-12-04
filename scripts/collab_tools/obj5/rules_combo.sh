#!/usr/bin/env bash
# Laptop (4 Dec night): can X6 k3 meet BOTH motor rules with one wrapper? wheel drive cap (wcap law, alpha 0.90 above
# 29 rad/s; earlier best on model_5500) + rear-knee cap above 11.9 / 11.85 rad/s. W 34, 0 ms, seeds 1 and 2.
#   xr119 = wheel 0.90/29 + knee c0.90 above 11.9      xr1185 = wheel 0.90/29 + knee above 11.85
#   xw90  = wheel 0.90/29 only (reference)
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/$1/final.pt $2 0 rear 0.90 29 $3 > /dev/null; }
mk xr119 0.90 11.9; mk xr1185 0.90 11.85; mk xw90 0.90 99
source rt_run.sh
for s in 1 2; do run subon xr119 34 0 $s & run subon xr1185 34 0 $s & wait; done
run subon xw90 34 0 1 & run subon xw90 34 0 2 & wait
python rt_rules.py x6k3 xw90 xr119 xr1185 -- 34 0
R=rt_runs
for a in x6k3 xw90 xr119 xr1185; do python run_speed.py $R/$a/subon_w34_l0_s1 $R/$a/subon_w34_l0_s2; done
python sc_pairs.py $R/xw90 $R/xr119 $R/xr1185 | grep pairs
echo COMBO_DONE
