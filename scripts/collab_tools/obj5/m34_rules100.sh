#!/usr/bin/env bash
# Laptop: when m34 @6200 is saved on Mars, pull it and measure the motor rules / speed / gap on physics logs
# (W 34 s1 / s2, W 33 s1, W 35 s1, 0 ms).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
R=claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
until ssh -i "$K" $M "ls $R/*_m34/model_6200_jit.pt" > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ssh -i "$K" $M "ls -d $R/*_m34 | tail -1")
mkdir -p pk/m34_6200
scp -q -i "$K" $M:$L/model_6200_jit.pt pk/m34_6200/final.pt
cp pk/m26/deploy.yaml pk/m34_6200/
source rt_run.sh
run subon m34_6200 34 0 1 & run subon m34_6200 34 0 2 & wait
run subon m34_6200 33 0 1 & run subon m34_6200 35 0 1 & wait
run subon m34_6200 34 0 9 & wait
for W in 34 33 35; do python rt_rules.py rt03 m34_6200 -- $W 0; done
R2=rt_runs
python run_speed.py $R2/m34_6200/subon_w34_l0_s1 $R2/m34_6200/subon_w34_l0_s2 $R2/m34_6200/subon_w33_l0_s1 $R2/m34_6200/subon_w35_l0_s1 $R2/m34_6200/subon_w34_l0_s9
python sc_pairs.py $R2/m34_6200 | grep pairs
echo M34R100_DONE
