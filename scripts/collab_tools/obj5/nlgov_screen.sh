#!/usr/bin/env bash
# Laptop (4 Dec deep check): NEAR-LIMIT wheel governor (wcap.py with wthr): forward drive <= alpha x limit only while the
# observed wheel speed > wthr rad/s; full drive below (launch). Physics-step logs at W 34, 0 ms, seeds 0-1 ->
# dash-window motor rules, 100 m, launch. Waits for the T4 screen (2 evaluators max on the laptop).
#   xg90t29 / xg90t31 / xg85t29 on model_5500;  mg90t29 on m26 @6050 (pk/m26)
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
until grep -q T4_DONE t4_screen.log 2>/dev/null; do sleep 20; done
for v in "xg90t29 x5500 0.90 29" "xg90t31 x5500 0.90 31" "xg85t29 x5500 0.85 29" "mg90t29 m26 0.90 29"; do
  set -- $v; mkdir -p pk/$1; cp pk/$2/deploy.yaml pk/$1/
  "$PY" -W ignore wcap.py pk/$2/final.pt pk/$1/final.pt $3 0 $4 > /dev/null
done
source rt_run.sh
for a in xg90t29 xg90t31 xg85t29 mg90t29; do run subon $a 34 0 0 & run subon $a 34 0 1; wait; done
"$PY" rt_rules.py m26 x5500 xc90 xg90t29 xg90t31 xg85t29 mg90t29 -- 34 0
"$PY" launch.py 34 0 m26 x5500 xg90t29 xg90t31 xg85t29 mg90t29
"$PY" gl_metrics.py m26 x5500 xc90 xg90t29 xg90t31 xg85t29 mg90t29
echo NLGOV_DONE
