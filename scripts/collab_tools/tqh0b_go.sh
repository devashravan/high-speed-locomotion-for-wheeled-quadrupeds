#!/usr/bin/env bash
# H0b (26 Nov): H0 slowed 6.12 -> 5.93 m/s by @825 while the legs reached ~35-37 %. Rerun from H0 @800 (6.07 m/s,
# thigh 29.5 / 37 %) with the velocity reward x2, per-joint lambda capped at 0.3 and aimed at 35 %.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqh0 | tail -1)
rm -f flc_tqh0b.txt
tmux new -d -s claude_tqh0b "XT_S2_VW=2.0 XT_TQH_LAM_MAX=0.3 XT_TQH_TARGET=0.35 bash tools/tqh_run.sh 150 4096 tqh0b $PWD/$R/model_800.pt"
sleep 2
tmux new -d -s claude_tqh0bw "bash tools/tq1_watch.sh tqh0b"
sleep 60
grep -m3 -A12 Traceback tqh0b.log
grep -E "Learning iteration" tqh0b.log | tail -1
tmux ls | grep claude_
