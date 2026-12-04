#!/usr/bin/env bash
# Laptop (4 Dec night): wheel cap settings that keep the wheel rule at W 33 with margin, under the earlier-return knee
# trim (kret A 0.10). Base = X6 k3; wheel cap via kcap.py (knee cap off: von 99); then kret.py A 0.10.
#   r10w85    = wheel alpha 0.85 above 29     r10w90t27 = alpha 0.90 above 27     r10w85t27 = alpha 0.85 above 27
# W 33 seeds 1 / 2 and W 34 seed 1 each.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mk() { mkdir -p pk/tmp_$1 pk/$1; cp pk/x6k3/deploy.yaml pk/$1/
       "$PY" -W ignore kcap.py pk/x6k3/final.pt pk/tmp_$1/final.pt 0.90 0 rear $2 $3 99 > /dev/null
       "$PY" -W ignore kret.py pk/tmp_$1/final.pt pk/$1/final.pt 0.10 > /dev/null; }
mk r10w85 0.85 29; mk r10w90t27 0.90 27; mk r10w85t27 0.85 27
source rt_run.sh
run subon r10w85 33 0 1 & run subon r10w85 33 0 2 & wait
run subon r10w90t27 33 0 1 & run subon r10w90t27 33 0 2 & wait
run subon r10w85t27 33 0 1 & run subon r10w85t27 33 0 2 & wait
run subon r10w85 34 0 1 & run subon r10w90t27 34 0 1 & wait
run subon r10w85t27 34 0 1 & wait
python rt_rules.py xrt10 r10w85 r10w90t27 r10w85t27 -- 33 0
python rt_rules.py xrt10 r10w85 r10w90t27 r10w85t27 -- 34 0
R=rt_runs
for a in xrt10 r10w85 r10w90t27 r10w85t27; do python run_speed.py $R/$a/subon_w33_l0_s1 $R/$a/subon_w34_l0_s1; done
python sc_pairs.py $R/r10w85 $R/r10w90t27 $R/r10w85t27 | grep pairs
echo WCAP33_DONE
