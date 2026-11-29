#!/usr/bin/env bash
# Objective B1b run (the team lead 27 Nov "Yes, build it"; Codex 117 / 118): from b1a_958, first leg-leg contact on flat ends
# the episode (-2 per event), 70 updates (10 critic warm-up + 60 actor), 4096 envs, then the checkpoint tests.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
free -g | sed -n 2p; df -h / | tail -1
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1a | tail -1)/model_958.pt
tmux kill-session -t claude_b1 2>/dev/null
rm -f speed/b1_b1b.txt
tmux new -d -s claude_b1 "XT_B_INIT=$INIT XT_B_TASK=ObjB1b bash tools/b1_run.sh 70 4096 b1b; bash tools/b1_watch.sh b1b"
sleep 2; tmux ls | grep claude
