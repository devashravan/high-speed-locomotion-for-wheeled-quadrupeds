#!/usr/bin/env bash
# r10 penalty weight baseline (Codex, plan 33 round 2): 5 updates at weight 1 from r9tb @89; read
# Episode_Reward/r10_knee_over against the total episode reward. usage: bash scripts/rl_ownfast/r10_base.sh <gpu>
set -u
cd ~/arpit-rl-ownfast
D=$HOME/arpit-rl-ownfast/logs/him_rsl_rl/mjlab/dhav1w/highspeed
B=$(ls -d $D/*_r9tb | tail -1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 PY=$HOME/.conda/envs/dhav/bin/python XT_R2_TEACHER_JIT=$D/2026-11-29_22-57-07_r1b/model_89_jit.pt \
  XT_R6_LAT_JIT=$D/2026-11-30_16-30-33_r5t/model_70_jit.pt XT_R5_MID_JIT=$(ls -d $D/*_r6a2 | tail -1)/model_70_jit.pt XT_R10_JIT= \
  XT_R10_W_KNEE=1 bash scripts/rl_ownfast/r10_train.sh $B/model_89.pt r10base 4096 5 cuda:0 > logs/r10base.log 2>&1
