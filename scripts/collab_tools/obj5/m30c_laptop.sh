#!/usr/bin/env bash
# Laptop: m30 @6100 physics-rate dashes (W34 0 ms seeds 1 / 2): motor rules, where the gap is smallest, knee saturation
# bands; compared with X6 k3 and xr119 on the same seeds.
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon m30_6100 34 0 1 & run subon m30_6100 34 0 2 & wait
python rt_rules.py m26 x6k3 xr119 m30_6100 -- 34 0
R=rt_runs
python run_speed.py $R/m26/subon_w34_l0_s1 $R/m30_6100/subon_w34_l0_s1 $R/m30_6100/subon_w34_l0_s2
python gap_where.py $R/m26/subon_w34_l0_s1 $R/m26/subon_w34_l0_s2 $R/x6k3/subon_w34_l0_s1 $R/x6k3/subon_w34_l0_s2 $R/xr119/subon_w34_l0_s1 $R/xr119/subon_w34_l0_s2 $R/m30_6100/subon_w34_l0_s1 $R/m30_6100/subon_w34_l0_s2
python knee_sat_hist.py $R/m30_6100/subon_w34_l0_s1
echo M30C_LAPTOP_DONE
