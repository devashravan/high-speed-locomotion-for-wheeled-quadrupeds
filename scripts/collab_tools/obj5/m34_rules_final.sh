#!/usr/bin/env bash
# Laptop: motor rules / speed / gap of m34 final (@6399) on physics logs: W 35 / 34 / 33, seeds 1-3, 0 ms; plus 20 ms dash
# W34 s1 (contacts) - waits until model_6399_jit.pt exists on Mars.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
R=claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
until ssh -i "$K" $M "ls $R/*_m34/model_6399_jit.pt" > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ssh -i "$K" $M "ls -d $R/*_m34 | tail -1")
mkdir -p pk/m34_6399
scp -q -i "$K" $M:$L/model_6399_jit.pt pk/m34_6399/final.pt
cp pk/m26/deploy.yaml pk/m34_6399/
source rt_run.sh
for W in 34 33 35; do
  run subon m34_6399 $W 0 1 & run subon m34_6399 $W 0 2 & wait
  run subon m34_6399 $W 0 3 & wait
done
run subon m34_6399 34 20 1 & wait
for W in 34 33 35; do python rt_rules.py m34_6399 -- $W 0; done
R2=rt_runs
for W in 34 33 35; do python run_speed.py $R2/m34_6399/subon_w${W}_l0_s1 $R2/m34_6399/subon_w${W}_l0_s2 $R2/m34_6399/subon_w${W}_l0_s3; done
python run_speed.py $R2/m34_6399/subon_w34_l20_s1
python sc_pairs.py $R2/m34_6399 | grep pairs
python front_ext_scan.py | grep "m34_6399\|runs,"
echo M34RF_DONE
