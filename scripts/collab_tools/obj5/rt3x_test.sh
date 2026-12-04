#!/usr/bin/env bash
# Laptop (4 Dec night): balanced teacher rt3x = X6 k3 + wheel cap 0.90 above 27 + rear-knee trim 0.12 + rear thighs +0.03
# + front-knee early-flexion trim A 0.08 (kfront). W34 s1 / s2, W35 s1, W33 s1. Also the m32 dip seed with the student +
# kfront A 0.08 (W33 s1) to check the smaller front trim still removes the dip.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
mkdir -p pk/tmpx1 pk/tmpx2 pk/tmpx3 pk/rt3x pk/m32kf8
cp pk/x6k3/deploy.yaml pk/rt3x/; cp pk/m26/deploy.yaml pk/m32kf8/
"$PY" -W ignore kcap.py pk/x6k3/final.pt pk/tmpx1/final.pt 0.90 0 rear 0.90 27 99 > /dev/null
"$PY" -W ignore kret.py pk/tmpx1/final.pt pk/tmpx2/final.pt 0.12 > /dev/null
"$PY" -W ignore joff.py pk/tmpx2/final.pt pk/tmpx3/final.pt "9:0.03,13:0.03" > /dev/null
"$PY" -W ignore kfront.py pk/tmpx3/final.pt pk/rt3x/final.pt 0.08
"$PY" -W ignore kfront.py pk/m32_6100/final.pt pk/m32kf8/final.pt 0.08
source rt_run.sh
run subon rt3x 34 0 1 & run subon rt3x 34 0 2 & wait
run subon rt3x 35 0 1 & run subon rt3x 33 0 1 & wait
run subon m32kf8 33 0 1 & wait
for W in 34 35 33; do python rt_rules.py rt03 rt3x m32kf8 -- $W 0; done
R=rt_runs
python run_speed.py $R/rt3x/subon_w34_l0_s1 $R/rt3x/subon_w34_l0_s2 $R/rt3x/subon_w35_l0_s1 $R/rt3x/subon_w33_l0_s1 $R/m32kf8/subon_w33_l0_s1
python sc_pairs.py $R/rt3x $R/m32kf8 | grep pairs
echo RT3X_DONE
