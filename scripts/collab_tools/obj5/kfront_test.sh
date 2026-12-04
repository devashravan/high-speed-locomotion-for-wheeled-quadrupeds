#!/usr/bin/env bash
# Laptop (4 Dec night; Codex 253 item 3): front-knee early-flexion trim. Mechanism test on the student that dipped:
# m32 @6100 + kfront at W33 s1 (dip 236) and W34 s9; cost / side effects on the teacher: rt03 + kfront W34 s1, W33 s1.
# Waits for the m33 +100 laptop rules check to finish (max 2 evaluators).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
until grep -q M33R100_DONE m33_rules100.txt 2>/dev/null; do sleep 20; done
mkdir -p pk/m32kf pk/rt03kf
cp pk/m26/deploy.yaml pk/m32kf/; cp pk/m26/deploy.yaml pk/rt03kf/
mkdir -p pk/m32_6100
test -f pk/m32_6100/final.pt || { echo "no m32_6100 jit"; exit 1; }
"$PY" -W ignore kfront.py pk/m32_6100/final.pt pk/m32kf/final.pt
"$PY" -W ignore kfront.py pk/rt03/final.pt pk/rt03kf/final.pt
source rt_run.sh
run subon m32kf 33 0 1 & run subon m32kf 34 0 9 & wait
run subon rt03kf 34 0 1 & run subon rt03kf 33 0 1 & wait
R=rt_runs
python run_speed.py $R/m32_6100/subon_w33_l0_s1 $R/m32kf/subon_w33_l0_s1 $R/m32_6100/subon_w34_l0_s9 $R/m32kf/subon_w34_l0_s9 $R/rt03/subon_w34_l0_s1 $R/rt03kf/subon_w34_l0_s1 $R/rt03/subon_w33_l0_s1 $R/rt03kf/subon_w33_l0_s1
python front_ext_scan.py | grep "m32kf\|rt03kf\|runs,"
python rt_rules.py m32kf rt03kf -- 33 0
python rt_rules.py m32kf rt03kf -- 34 0
python sc_pairs.py $R/m32kf $R/rt03kf | grep pairs
echo KFRONT_DONE
