#!/usr/bin/env bash
# Laptop: physics-rate logs of Robust3 vs m35 @6500 on 10 cm blocks (W34, command 7, seed 2 and 4), for the gait comparison.
cd "/d/inter iit/collab/obj5"
mkdir -p pk/robust3
cp "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/rith_robust3/model_1000_jit.pt" pk/robust3/final.pt
cp "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/rith_robust3/params/deploy.yaml" pk/robust3/deploy.yaml
source rt_run.sh
TAG=_blk
run subon robust3 34 0 2 --terrain blocks --terrain-height 0.10 & run subon m35_6500 34 0 2 --terrain blocks --terrain-height 0.10 & wait
run subon robust3 34 0 4 --terrain blocks --terrain-height 0.10 & run subon m35_6500 34 0 4 --terrain blocks --terrain-height 0.10 & wait
echo BLKCMP_DONE
