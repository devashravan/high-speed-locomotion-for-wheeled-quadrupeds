#!/usr/bin/env bash
# Laptop (4 Dec night): does a backward rear-thigh offset give the compliant teacher (r10w90t27) its wheel gap back?
# rt03 = rear thighs +0.03 rad, rt05 = +0.05 rad. W34 seeds 1 / 2, then W33 s1 each. Rules, speed, gap, pairs.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/$1; cp pk/x6k3/deploy.yaml pk/$1/; "$PY" -W ignore joff.py pk/r10w90t27/final.pt pk/$1/final.pt "$2" > /dev/null; }
mk rt03 "9:0.03,13:0.03"; mk rt05 "9:0.05,13:0.05"
source rt_run.sh
run subon rt03 34 0 1 & run subon rt03 34 0 2 & wait
run subon rt05 34 0 1 & run subon rt05 34 0 2 & wait
run subon rt03 33 0 1 & run subon rt05 33 0 1 & wait
python rt_rules.py r10w90t27 rt03 rt05 -- 34 0
python rt_rules.py r10w90t27 rt03 rt05 -- 33 0
R=rt_runs
python run_speed.py $R/r10w90t27/subon_w34_l0_s1 $R/r10w90t27/subon_w34_l0_s2 $R/rt03/subon_w34_l0_s1 $R/rt03/subon_w34_l0_s2 $R/rt05/subon_w34_l0_s1 $R/rt05/subon_w34_l0_s2 $R/rt03/subon_w33_l0_s1 $R/rt05/subon_w33_l0_s1
python gap_where.py $R/rt03/subon_w34_l0_s1 $R/rt05/subon_w34_l0_s1
python stride_cmp.py $R/rt03/subon_w34_l0_s1 $R/rt05/subon_w34_l0_s1
python sc_pairs.py $R/rt03 $R/rt05 | grep pairs
echo JOFF_DONE
