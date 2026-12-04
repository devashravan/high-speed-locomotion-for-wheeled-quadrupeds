#!/usr/bin/env bash
# Laptop: motor rules / speed / gap of one m36 checkpoint on physics logs: W 35 / 34 / 33, seeds 1-3, 0 ms (9 dashes, the
# 9 / 9 gate) + 20 ms dash W34 s1. Waits until model_<it>_jit.pt exists on Mars. Usage: bash m35_rules.sh <it>
IT=$1
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
R=claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
until ssh -i "$K" $M "ls $R/*_m36c/model_${IT}_jit.pt" > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ssh -i "$K" $M "ls -d $R/*_m36c | tail -1")
A=m36c_$IT
mkdir -p pk/$A
scp -q -i "$K" $M:$L/model_${IT}_jit.pt pk/$A/final.pt
cp pk/m26/deploy.yaml pk/$A/
source rt_run.sh
for W in 34 33 35; do
  run subon $A $W 0 1 & run subon $A $W 0 2 & wait
  run subon $A $W 0 3 & wait
done
run subon $A 34 20 1 & wait
for W in 34 33 35; do "$PYV" rt_rules.py $A -- $W 0; done
R2=rt_runs
for W in 34 33 35; do "$PYV" run_speed.py $R2/$A/subon_w${W}_l0_s1 $R2/$A/subon_w${W}_l0_s2 $R2/$A/subon_w${W}_l0_s3; done
"$PYV" run_speed.py $R2/$A/subon_w34_l20_s1
"$PYV" sc_pairs.py $R2/$A | grep pairs
echo M36CR_${IT}_DONE
