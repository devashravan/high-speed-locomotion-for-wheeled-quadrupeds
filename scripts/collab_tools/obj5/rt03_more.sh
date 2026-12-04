#!/usr/bin/env bash
# Laptop: rt03 motor rules at W 35 (s1 / s2), W 34 s3, W 33 s2; then 20 ms dash W34 s1 (contacts / gap).
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon rt03 35 0 1 & run subon rt03 35 0 2 & wait
run subon rt03 34 0 3 & run subon rt03 33 0 2 & wait
run subon rt03 34 20 1 & wait
for W in 35 34 33; do python rt_rules.py rt03 -- $W 0; done
R=rt_runs
python run_speed.py $R/rt03/subon_w35_l0_s1 $R/rt03/subon_w35_l0_s2 $R/rt03/subon_w34_l0_s3 $R/rt03/subon_w33_l0_s2 $R/rt03/subon_w34_l20_s1
python sc_pairs.py $R/rt03 | grep pairs
echo RT03MORE_DONE
