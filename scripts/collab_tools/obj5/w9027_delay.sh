#!/usr/bin/env bash
# Laptop: provisional teacher r10w90t27 under action delay: dash W34 at 10 / 20 ms, seeds 1 / 2 (self-contacts, gap,
# speed, rules), for comparison with m26 (dash20 W34 12-seed min gap 250.3, dash10 276.5).
cd "/d/inter iit/collab/obj5"
source rt_run.sh
run subon r10w90t27 34 20 1 & run subon r10w90t27 34 20 2 & wait
run subon r10w90t27 34 10 1 & run subon r10w90t27 34 10 2 & wait
python rt_rules.py r10w90t27 -- 34 20
python rt_rules.py r10w90t27 -- 34 10
R=rt_runs
python run_speed.py $R/r10w90t27/subon_w34_l20_s1 $R/r10w90t27/subon_w34_l20_s2 $R/r10w90t27/subon_w34_l10_s1 $R/r10w90t27/subon_w34_l10_s2
python sc_pairs.py $R/r10w90t27/subon_w34_l20_s1 $R/r10w90t27/subon_w34_l20_s2 $R/r10w90t27/subon_w34_l10_s1 $R/r10w90t27/subon_w34_l10_s2 | grep pairs
echo W9027D_DONE
