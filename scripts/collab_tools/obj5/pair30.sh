#!/usr/bin/env bash
# Laptop: which self-contact pair at 30 ms? m26 and X6 k3, dash W34 30 ms, seeds that failed on Mars (m26 s2 s3, X6 s2 s6).
# Waits for rules_combo.sh to finish (max 2 evaluators on the laptop).
cd "/d/inter iit/collab/obj5"
until grep -q COMBO_DONE rules_combo.txt 2>/dev/null; do sleep 20; done
source rt_run.sh
run subon m26 34 30 2 & run subon m26 34 30 3 & wait
run subon x6k3 34 30 2 & run subon x6k3 34 30 6 & wait
R=rt_runs
python sc_pairs.py $R/m26/subon_w34_l30_s2 $R/m26/subon_w34_l30_s3 $R/x6k3/subon_w34_l30_s2 $R/x6k3/subon_w34_l30_s6
python knee_speed.py $R/m26/subon_w34_l30_s2 $R/m26/subon_w34_l30_s3 $R/x6k3/subon_w34_l30_s2 $R/x6k3/subon_w34_l30_s6
echo PAIR30_DONE
