#!/usr/bin/env bash
# Launch TQS6 from TQS5 @875 plus its watcher, then show the first log lines.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqs5 | tail -1)
tmux new -d -s claude_tqs6 "bash tools/tqs6.sh $PWD/$R/model_875.pt"
sleep 2
tmux new -d -s claude_tqs6w "bash tools/tq1_watch.sh tqs6"
sleep 100
grep -m3 -A12 Traceback tqs6.log
grep -E "Learning iteration" tqs6.log | tail -1
grep -E "s_stats/s_(rear_thigh_drive_w|front_thigh_drive_w|r_tq_rear_thigh_drive):" tqs6.log | tail -3
