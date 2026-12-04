#!/bin/bash
# Pull m30 final (@6399) from Mars into runs/m30_6399 (checkpoint, jit, params, battery json, patches, README), zip it.
set -e
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m30_6399"
O="/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"
M="mars@10.61.0.192"
L="claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_09-58-03_m30"
mkdir -p "$D/params"
scp -q -i "$K" "$M:$L/model_6399.pt" "$D/"
scp -q -i "$K" "$M:$L/model_6399_jit.pt" "$D/"
scp -q -i "$K" "$M:$L/params/agent.yaml" "$D/params/"
scp -q -i "$K" "$M:$L/params/env.yaml" "$D/params/"
scp -q -i "$K" "$M:claude_stab/m16p/train/stages/m30.env" "$D/params/"
cp "$O/pk/m26/deploy.yaml" "$D/deploy.yaml"
cp "$O/pk/m26/deploy.yaml" "$D/params/deploy.yaml"
for f in patch_m28.py patch_m29.py patch_m30.py m30_setup.sh x6teach.py zero5_m30_6399.json zero5_m30c_6100.json; do
  cp "$O/$f" "$D/params/"
done
cp "$O/pk/x6k3_teacher.pt" "$D/params/teacher_x6k3.pt"
md5sum "$D/model_6399_jit.pt"
