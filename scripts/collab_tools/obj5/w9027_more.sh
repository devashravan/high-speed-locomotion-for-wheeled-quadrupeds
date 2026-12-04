#!/usr/bin/env bash
# Laptop: r10w90t27 rules at W 35 (s1 / s2) and W 34 s2 / s3, plus r10w85 at W 35 s1.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon r10w90t27 35 0 1 & run subon r10w90t27 35 0 2 & wait
run subon r10w90t27 34 0 2 & run subon r10w90t27 34 0 3 & wait
run subon r10w85 35 0 1 & wait
python rt_rules.py r10w90t27 r10w85 -- 35 0
python rt_rules.py r10w90t27 -- 34 0
R=rt_runs
python run_speed.py $R/r10w90t27/subon_w35_l0_s1 $R/r10w90t27/subon_w35_l0_s2 $R/r10w90t27/subon_w34_l0_s2 $R/r10w90t27/subon_w34_l0_s3 $R/r10w85/subon_w35_l0_s1
echo W9027_DONE
