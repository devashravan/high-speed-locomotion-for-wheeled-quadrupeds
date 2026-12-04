#!/usr/bin/env bash
# Laptop (4 Dec night): speed-gated rear-knee drive cap on X6 k3 (cap acts only above |dq| = von). W 34, 0 ms, seed 1.
#   xkv110 = c 0.90 von 11.0    xkv115 = c 0.90 von 11.5    xkv94 = c 0.94 von 11.0    xkv105 = c 0.90 von 10.5
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/$1/final.pt $2 0 rear 0 5 $3 > /dev/null; }
mk xkv110 0.90 11.0; mk xkv115 0.90 11.5; mk xkv94 0.94 11.0; mk xkv105 0.90 10.5
source rt_run.sh
run subon xkv110 34 0 1 & run subon xkv115 34 0 1 & wait
run subon xkv94 34 0 1 & run subon xkv105 34 0 1 & wait
python rt_rules.py x6k3 xkv105 xkv110 xkv115 xkv94 -- 34 0
R=rt_runs
python run_speed.py $R/x6k3/subon_w34_l0_s1 $R/xkv105/subon_w34_l0_s1 $R/xkv110/subon_w34_l0_s1 $R/xkv115/subon_w34_l0_s1 $R/xkv94/subon_w34_l0_s1
python knee_sat_hist.py $R/xkv110/subon_w34_l0_s1 $R/xkv115/subon_w34_l0_s1
python sc_pairs.py $R/xkv105/subon_w34_l0_s1 $R/xkv110/subon_w34_l0_s1 $R/xkv115/subon_w34_l0_s1 $R/xkv94/subon_w34_l0_s1 | grep pairs
echo KCAP2_DONE
