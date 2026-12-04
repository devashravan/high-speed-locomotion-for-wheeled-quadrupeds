#!/usr/bin/env bash
# Laptop (4 Dec night): knee-rule trade-off curve on X6 k3, W 34, 0 ms, seeds 1 and 2: cap above 11.85 / 11.9 / 11.95,
# plus the uncapped X6 and von 11.8 / 12.0 on seed 2 (seed 1 done in kcap_screen3).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/$1/final.pt $2 0 rear 0 5 $3 > /dev/null; }
mk xkv1185 0.90 11.85; mk xkv119 0.90 11.9; mk xkv1195 0.90 11.95
source rt_run.sh
run subon xkv1185 34 0 1 & run subon xkv119 34 0 1 & wait
run subon xkv1195 34 0 1 & run subon x6k3 34 0 2 & wait
run subon xkv118 34 0 2 & run subon xkv120 34 0 2 & wait
run subon xkv119 34 0 2 & run subon xkv1185 34 0 2 & wait
run subon xkv1195 34 0 2 & wait
python rt_rules.py x6k3 xkv118 xkv1185 xkv119 xkv1195 xkv120 -- 34 0
R=rt_runs
for a in x6k3 xkv118 xkv1185 xkv119 xkv1195 xkv120; do python run_speed.py $R/$a/subon_w34_l0_s1 $R/$a/subon_w34_l0_s2; done
python sc_pairs.py $R/xkv1185 $R/xkv119 $R/xkv1195 | grep pairs
echo KCAP4_DONE
