#!/usr/bin/env bash
# Laptop: motor rules of xr119 (X6 k3 + wheel cap 0.90/29 + knee cap above 11.9) on more conditions: W 34 seeds 3 / 4,
# W 33 and W 35 seeds 1 / 2, plus X6 k3 uncapped at W 33 / 35 seed 1 for reference. Waits for pair30.sh.
cd "/d/inter iit/collab/obj5"
until grep -q PAIR30_DONE pair30.txt 2>/dev/null; do sleep 20; done
source rt_run.sh
run subon xr119 34 0 3 & run subon xr119 34 0 4 & wait
run subon xr119 33 0 1 & run subon xr119 33 0 2 & wait
run subon xr119 35 0 1 & run subon xr119 35 0 2 & wait
run subon x6k3 33 0 1 & run subon x6k3 35 0 1 & wait
for W in 34 33 35; do python rt_rules.py x6k3 xr119 -- $W 0; done
R=rt_runs
for W in 34 33 35; do python run_speed.py $R/x6k3/subon_w${W}_l0_s1 $R/xr119/subon_w${W}_l0_s1 $R/xr119/subon_w${W}_l0_s2 $R/xr119/subon_w${W}_l0_s3 $R/xr119/subon_w${W}_l0_s4 2>/dev/null; done
echo XR119RULES_DONE
