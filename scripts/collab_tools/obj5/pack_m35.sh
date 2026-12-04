#!/usr/bin/env bash
# Laptop: package m35 @<it> into runs/m35_<it>/ + runs/m35_<it>.zip (layout as runs/m30_6399). Usage: bash pack_m35.sh 6500
IT=$1
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
RUN=claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_14-04-00_m35
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m35_$IT"
mkdir -p "$D/params"
scp -q -i "$K" $M:$RUN/model_$IT.pt $M:$RUN/model_${IT}_jit.pt "$D/"
scp -q -i "$K" $M:$RUN/params/agent.yaml $M:$RUN/params/deploy.yaml $M:$RUN/params/env.yaml "$D/params/"
scp -q -i "$K" $M:claude_stab/m16p/train/stages/m35.env "$D/params/"
cp "$D/params/deploy.yaml" "$D/deploy.yaml"
cp m35_setup.sh patch_m28.py patch_m29.py patch_m30.py patch_m31.py patch_m32.py patch_m34.py patch_m35.py patch_m35b.py \
   x6qteach.py qref_vhat.py build_q_teachers.sh m35_check.sh m35_gates.py zero5_m35_$IT.json "$D/params/"
cp pk/rt3q10/final.pt "$D/params/teacher_rt3q10.pt"
[ -f m35_rules$IT.txt ] && grep -v "^done " m35_rules$IT.txt > "$D/params/motor_rules_$IT.txt"
md5sum "$D/model_${IT}_jit.pt" pk/m35_$IT/final.pt "$D/deploy.yaml" pk/m26/deploy.yaml pk/m34_6399/deploy.yaml
ls -la "$D" "$D/params"
