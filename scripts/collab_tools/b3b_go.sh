#!/usr/bin/env bash
# Objective B3b: B3 (contact ends the episode on every tile) + rough-tile speed caps raised (patch_objb3.py), from
# b1d_1076 (0 ms hold target too, lambda 100), 10 + 60 updates; then b3_watch.sh.  Usage: b3b_go.sh <run> [it] [caps]
cd $HOME/claude_stab; RN=${1:-b3b}; IT=${2:-70}; CAPS=${3:-obstacles:5.5,random_rough:6.0}
pgrep -f "train.py --task" > /dev/null && { echo "training already running, not starting"; exit 1; }
~/venvs/dhav/bin/python tools/patch_objb3.py $PWD
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1)/model_1076.pt
tmux kill-session -t claude_b3 2>/dev/null
rm -f speed/b3_$RN.txt
tmux new -d -s claude_b3 "XT_B3_CAPS=$CAPS XT_B_TERM_ALL=1 XT_B_INIT=$INIT XT_B_ANCHOR=$INIT XT_B_TASK=ObjB3 XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=100 XT_B_LR=${XT_B_LR:-1e-5} bash tools/b1_run.sh $IT 4096 $RN; bash tools/b3_watch.sh $RN"
sleep 60; tmux ls | grep claude; grep -a -A10 Traceback $RN.log | head; grep -a "Learning iteration" $RN.log | tail -1
