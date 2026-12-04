#!/usr/bin/env bash
# Laptop: m29 @6399 dash at W 34 with the training-style knee braking (plateau, XT_LEG_BRAKE != mirror), seeds 1-2,
# to confirm the calf-hip fold comes from the braking-law gap. Then pairs + knee speeds.
cd "/d/inter iit/collab/obj5"
source rt_run_b.sh
export BRAKE=plateau TAG=_plat
run subon m29_6399 34 0 1 &
run subon m29_6399 34 0 2 &
wait
python sc_pairs.py rt_runs/m29_6399/subon_w34_l0_s1_plat rt_runs/m29_6399/subon_w34_l0_s2_plat
python knee_speed.py rt_runs/m29_6399/subon_w34_l0_s1_plat rt_runs/m29_6399/subon_w34_l0_s2_plat
grep -a "INFO.*BRAKE\|braking\|contacts" rt_runs/m29_6399/subon_w34_l0_s1_plat/log.txt | head -4
