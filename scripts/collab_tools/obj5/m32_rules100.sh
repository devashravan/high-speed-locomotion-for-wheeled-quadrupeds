#!/usr/bin/env bash
# Laptop: when m32 @6100 is saved on Mars, pull it and measure the motor rules / speed / gap on physics logs
# (W 34 s1 / s2, W 33 s1, W 35 s1, 0 ms).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
R=claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
until ssh -i "$K" $M "ls $R/*_m32/model_6100_jit.pt" > /dev/null 2>&1; do sleep 30; done
sleep 20
L=$(ssh -i "$K" $M "ls -d $R/*_m32 | tail -1")
mkdir -p pk/m32_6100
scp -q -i "$K" $M:$L/model_6100_jit.pt pk/m32_6100/final.pt
cp pk/m26/deploy.yaml pk/m32_6100/
source rt_run.sh
run subon m32_6100 34 0 1 & run subon m32_6100 34 0 2 & wait
run subon m32_6100 33 0 1 & run subon m32_6100 35 0 1 & wait
run subon m32_6100 34 0 9 & wait
for W in 34 33 35; do python rt_rules.py rt03 m32_6100 -- $W 0; done
R2=rt_runs
python run_speed.py $R2/m32_6100/subon_w34_l0_s1 $R2/m32_6100/subon_w34_l0_s2 $R2/m32_6100/subon_w33_l0_s1 $R2/m32_6100/subon_w35_l0_s1 $R2/m32_6100/subon_w34_l0_s9
python sc_pairs.py $R2/m32_6100 | grep pairs
echo M32R100_DONE
