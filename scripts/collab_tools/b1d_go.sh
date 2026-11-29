#!/usr/bin/env bash
# Objective B1d (the team lead 27 Nov: "do this for 40 more updates, see if it has worked, select best checkpoint"):
# continue B1c from b1c_1027: same task, hold target still b1a_958 on the 0 ms episodes, lambda 100 (was 50),
# 50 updates = 10 critic warm-up (a resume restarts the warm-up counter) + 40 actor, then the checkpoint tests.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
free -g | sed -n 2p; df -h / | tail -1
ANCH=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1a | tail -1)/model_958.pt
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1c | tail -1)/model_1027.pt
tmux kill-session -t claude_b1 2>/dev/null
rm -f speed/b1_b1d.txt
tmux new -d -s claude_b1 "XT_B_INIT=$INIT XT_B_ANCHOR=$ANCH XT_B_TASK=ObjB1c XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=${1:-100} bash tools/b1_run.sh 50 4096 b1d; bash tools/b1_watch.sh b1d"
sleep 2; tmux ls | grep claude
