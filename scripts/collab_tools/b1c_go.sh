#!/usr/bin/env bash
# Objective B1c run (the team lead 27 Nov "Yes, rerun"; Codex 119): B1b + BC hold to b1a_958 on the 0 ms episodes only
# (XT_B_BC_LAGMAX 0, Codex), lambda 50 (smoke at lambda 5: BC / PPO gradient ratio only 0.02-0.04 at 0.01 rmse), from
# b1a_958, 70 updates (10 critic warm-up + 60 actor), 4096 envs, then the checkpoint tests.
cd $HOME/claude_stab
pgrep -f "eval_scenario|train.py --task" > /dev/null && { echo "something is already running, not starting"; exit 1; }
free -g | sed -n 2p; df -h / | tail -1
INIT=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1a | tail -1)/model_958.pt
tmux kill-session -t claude_b1 2>/dev/null
rm -f speed/b1_b1c.txt
tmux new -d -s claude_b1 "XT_B_INIT=$INIT XT_B_ANCHOR=$INIT XT_B_TASK=ObjB1c XT_B_BCMASK=1 XT_B_BC_LAGMAX=0 XT_Y_BC=${1:-50} bash tools/b1_run.sh 70 4096 b1c; bash tools/b1_watch.sh b1c"
sleep 2; tmux ls | grep claude
