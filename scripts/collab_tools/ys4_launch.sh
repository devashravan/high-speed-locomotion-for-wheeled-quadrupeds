#!/usr/bin/env bash
# YS4 (26 Nov, ChatGPT Round 94 item 8): init YS3-620, protected teacher W3B-587, turning teacher A3 with the inner rear
# lift x1.17 (70 mm), phase sync on, same 60-update schedule.
cd $HOME/claude_stab
I=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_ys3 | tail -1)/model_620.pt
tmux new -d -s claude_ys4 "INIT_CK=$PWD/$I XT_ST_SYNC=1 XT_ST_IR=1.17 bash tools/ys_run.sh ys4"
sleep 2; tmux ls | grep ys4
