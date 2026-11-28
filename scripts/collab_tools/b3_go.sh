#!/usr/bin/env bash
# Objective B3 (27 Nov night): latency on ROUGH ground. H ablation of b1d_1076: 20 ms alone self-collides 3/3 on uneven
# 6 cm and bars 10 cm (clean on flat) because B1b's contact termination was flat-only. B3 = B1c task with
# XT_B_TERM_ALL=1 (first leg-leg contact ends the episode on every tile), from b1d_1076 (also the 0 ms hold target,
# lambda 100), 10 warm-up + 60 actor updates, LR 1e-5; then b3_watch.sh.
cd $HOME/claude_stab; RN=${1:-b3a}; IT=${2:-70}
pgrep -f "train.py --task" > /dev/null && { echo "training already running, not starting"; exit 1; }
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1)/model_1076.pt
tmux kill-session -t claude_b3 2>/dev/null
rm -f speed/b3_$RN.txt
tmux new -d -s claude_b3 "XT_B_TERM_ALL=1 XT_B_INIT=$INIT XT_B_ANCHOR=$INIT XT_B_TASK=ObjB1c XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=100 XT_B_LR=${XT_B_LR:-1e-5} bash tools/b1_run.sh $IT 4096 $RN; bash tools/b3_watch.sh $RN"
sleep 2; tmux ls | grep claude; df -h / | tail -1
