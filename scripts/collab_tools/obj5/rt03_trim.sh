#!/usr/bin/env bash
# Laptop: more knee margin for the rt03 teacher. rt03a12 / rt03a15 = X6 k3 + wheel cap 0.90 above 27 + trim A 0.12 / 0.15
# + rear thighs +0.03. W35 s1 (worst knee) and W34 s1.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/tmp1_$1 pk/tmp2_$1 pk/$1; cp pk/x6k3/deploy.yaml pk/$1/
       "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/tmp1_$1/final.pt 0.90 0 rear 0.90 27 99 > /dev/null
       "$PY" -W ignore kret.py pk/tmp1_$1/final.pt pk/tmp2_$1/final.pt $2 > /dev/null
       "$PY" -W ignore joff.py pk/tmp2_$1/final.pt pk/$1/final.pt "9:0.03,13:0.03" > /dev/null; }
mk rt03a12 0.12; mk rt03a15 0.15
source rt_run.sh
run subon rt03a12 35 0 1 & run subon rt03a15 35 0 1 & wait
run subon rt03a12 34 0 1 & run subon rt03a15 34 0 1 & wait
python rt_rules.py rt03 rt03a12 rt03a15 -- 35 0
python rt_rules.py rt03 rt03a12 rt03a15 -- 34 0
R=rt_runs
for a in rt03 rt03a12 rt03a15; do python run_speed.py $R/$a/subon_w35_l0_s1 $R/$a/subon_w34_l0_s1; done
python sc_pairs.py $R/rt03a12 $R/rt03a15 | grep pairs
echo RT03TRIM_DONE
