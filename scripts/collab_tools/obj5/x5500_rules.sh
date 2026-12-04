#!/usr/bin/env bash
# Laptop: physics-step logs of model_5500 (pk/x5500) at W 34, 0 ms, seeds 0-2 -> motor rules (rt_rules.py) and launch
# timing (launch.py), next to m26 @6050 (rt_runs/m26, same cells) and g1.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
source rt_run.sh
run subon x5500 34 0 0 & run subon x5500 34 0 1; wait
run subon x5500 34 0 2
"$PY" rt_rules.py g1 m26 x5500 -- 34 0
"$PY" launch.py 34 0 g1 m26 x5500
"$PY" gl_metrics.py g1 m26 x5500
echo X5500_RULES_DONE
