#!/usr/bin/env bash
# Laptop: confirm the self-contact pair of T6 on two seeds that failed in the Mars 12-seed screen (dash0 W 34 s2, s3).
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon t6k2_w34 34 0 2 &
run subon t6k2_w34 34 0 3 &
wait
python sc_pairs.py rt_runs/t6k2_w34/subon_w34_l0_s2 rt_runs/t6k2_w34/subon_w34_l0_s3
python knee_speed.py rt_runs/t6k2_w34/subon_w34_l0_s2 rt_runs/t6k2_w34/subon_w34_l0_s3
python knee_fold.py rt_runs/t6k2_w34/subon_w34_l0_s2 rt_runs/t6k2_w34/subon_w34_l0_s3 | grep -a "self-contact\|t  "
