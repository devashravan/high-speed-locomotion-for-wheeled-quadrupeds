#!/usr/bin/env bash
# Mars: run mars_pose_test.py with the m29 stage environment (CPU only); output in ~/claude_stab/obj5/pose_test.txt.
cd ~/claude_stab/m16p
set -a; source train/stages/m29.env; set +a
WARP=${WARP:-0} CUDA_VISIBLE_DEVICES=${CVD:-""} MUJOCO_GL=egl ~/venvs/dhav/bin/python -W ignore ~/claude_stab/obj5/mars_pose_test.py > ~/claude_stab/obj5/pose_test.txt 2>&1
grep -v "^\[INFO\]" ~/claude_stab/obj5/pose_test.txt | tail -50
