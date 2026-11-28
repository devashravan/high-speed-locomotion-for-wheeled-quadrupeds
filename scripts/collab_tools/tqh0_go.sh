#!/usr/bin/env bash
# Launch TQW-H0 (150 updates, 4096 envs) from TQW Stage A @750 + the checkpoint watcher.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqwa | tail -1)
rm -f flc_tqh0.txt
tmux new -d -s claude_tqh0 "bash tools/tqh_run.sh 150 4096 tqh0 $PWD/$R/model_750.pt"
sleep 2
tmux new -d -s claude_tqh0w "bash tools/tq1_watch.sh tqh0"
sleep 60
grep -m3 -A12 Traceback tqh0.log
grep -E "Learning iteration" tqh0.log | tail -1
tmux ls | grep claude_
