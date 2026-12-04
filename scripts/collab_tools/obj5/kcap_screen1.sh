#!/usr/bin/env bash
# Laptop (4 Dec night): rear-knee drive cap on X6 k3, first pass. One dash each (W 34, 0 ms, seed 1, physics-rate logs),
# two evaluators at a time; then motor rule (rt_rules.py), knee speeds, self-contact pairs, 100 m time.
#   xk90m0  = c 0.90 km 0      xk90m5 = c 0.90 km 0.5     xk85m5 = c 0.85 km 0.5     xk90m10 = c 0.90 km 1.0
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/$1/final.pt $2 $3 rear > /dev/null; }
mk xk90m0 0.90 0.0; mk xk90m5 0.90 0.5; mk xk85m5 0.85 0.5; mk xk90m10 0.90 1.0
mkdir -p pk/x6k3; ls pk/x6k3
source rt_run.sh
run subon x6k3 34 0 1 & run subon xk90m0 34 0 1 & wait
run subon xk90m5 34 0 1 & run subon xk85m5 34 0 1 & wait
run subon xk90m10 34 0 1 & wait
python rt_rules.py x6k3 xk90m0 xk90m5 xk85m5 xk90m10 -- 34 0
python knee_speed.py rt_runs/x6k3/subon_w34_l0_s1 rt_runs/xk90m0/subon_w34_l0_s1 rt_runs/xk90m5/subon_w34_l0_s1 rt_runs/xk85m5/subon_w34_l0_s1 rt_runs/xk90m10/subon_w34_l0_s1
python sc_pairs.py rt_runs/x6k3/subon_w34_l0_s1 rt_runs/xk90m0/subon_w34_l0_s1 rt_runs/xk90m5/subon_w34_l0_s1 rt_runs/xk85m5/subon_w34_l0_s1 rt_runs/xk90m10/subon_w34_l0_s1 | grep pairs
for a in x6k3 xk90m0 xk90m5 xk85m5 xk90m10; do echo "$a $(grep -a 'time to\|100 m\|peak' rt_runs/$a/subon_w34_l0_s1/log.txt | head -3 | tr '\n' ' ')"; done
echo KCAP1_DONE
