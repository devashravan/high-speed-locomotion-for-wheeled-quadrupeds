#!/usr/bin/env bash
# Laptop (4 Dec night): verify Codex 249's "earlier return" rear-knee trim on xw90 (X6 k3 + wheel cap 0.90 above 29).
# A = 0.10 / 0.15, W 34 seeds 1 / 2, then W 33 / 35 seed 1 for A 0.10. Rules, speed, gap, pairs.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kret.py pk/xw90/final.pt pk/$1/final.pt $2 > /dev/null; }
mk xrt10 0.10; mk xrt15 0.15
source rt_run.sh
run subon xrt10 34 0 1 & run subon xrt10 34 0 2 & wait
run subon xrt15 34 0 1 & run subon xrt15 34 0 2 & wait
run subon xrt10 33 0 1 & run subon xrt10 35 0 1 & wait
python rt_rules.py xw90 xr119 xrt10 xrt15 -- 34 0
python rt_rules.py xr119 xrt10 -- 33 0
python rt_rules.py xr119 xrt10 -- 35 0
R=rt_runs
python run_speed.py $R/xw90/subon_w34_l0_s1 $R/xw90/subon_w34_l0_s2 $R/xrt10/subon_w34_l0_s1 $R/xrt10/subon_w34_l0_s2 $R/xrt15/subon_w34_l0_s1 $R/xrt15/subon_w34_l0_s2 $R/xrt10/subon_w33_l0_s1 $R/xrt10/subon_w35_l0_s1
python sc_pairs.py $R/xrt10 $R/xrt15 | grep pairs
python knee_sat_hist.py $R/xrt10/subon_w34_l0_s1
echo KRET_DONE
