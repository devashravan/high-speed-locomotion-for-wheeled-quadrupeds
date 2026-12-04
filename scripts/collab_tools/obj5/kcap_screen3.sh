#!/usr/bin/env bash
# Laptop (4 Dec night): knee cap only very near the no-load speed, to find the cheapest way to take the rear knee from
# 36.8 % to < 35 %. X6 k3, W 34, 0 ms, seed 1. xkv118 = c 0.90 von 11.8; xkv120 = c 0.90 von 12.0
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/$1/final.pt $2 0 rear 0 5 $3 > /dev/null; }
mk xkv118 0.90 11.8; mk xkv120 0.90 12.0
source rt_run.sh
run subon xkv118 34 0 1 & run subon xkv120 34 0 1 & wait
python rt_rules.py x6k3 xkv118 xkv120 -- 34 0
R=rt_runs
python run_speed.py $R/x6k3/subon_w34_l0_s1 $R/xkv118/subon_w34_l0_s1 $R/xkv120/subon_w34_l0_s1
python knee_sat_hist.py $R/xkv118/subon_w34_l0_s1
echo KCAP3_DONE
