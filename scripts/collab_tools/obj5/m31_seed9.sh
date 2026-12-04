#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon m31_6100 34 0 9 & run subon rt03 34 0 9 & wait
R=rt_runs
python run_speed.py $R/m31_6100/subon_w34_l0_s9 $R/rt03/subon_w34_l0_s9
python gap_where.py $R/m31_6100/subon_w34_l0_s9 $R/rt03/subon_w34_l0_s9
python stride_cmp.py $R/m31_6100/subon_w34_l0_s9 $R/rt03/subon_w34_l0_s9
python rt_rules.py m31_6100 rt03 -- 34 0
echo SEED9_DONE
