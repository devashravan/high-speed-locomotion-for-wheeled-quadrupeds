#!/usr/bin/env bash
# Mars: after m30 training exits, copy its last checkpoint into checkpoints/m30/ and run the fold diagnostic from it.
R=~/claude_stab/m16p
until grep -a -q TRAIN_EXIT $R/m30.log 2>/dev/null || [ -f $R/m30.log.gz ]; do sleep 30; done
L=$(ls -d $R/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m30 | tail -1)
mkdir -p $R/checkpoints/m30
cp $L/model_6399.pt $R/checkpoints/m30/model_6399.pt
md5sum $R/checkpoints/m30/model_6399.pt
bash ~/claude_stab/obj5/m30d_setup.sh checkpoints/m30/model_6399.pt 30
