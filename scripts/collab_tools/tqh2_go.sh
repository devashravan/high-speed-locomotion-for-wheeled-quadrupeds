#!/usr/bin/env bash
# Steps 4+5 = H1b/H2 (26 Nov): H1 at weight 0.5 barely moved rear-thigh swing braking (76 -> 73 W; cost -0.37/s vs
# +33/s velocity). From H1 @925 (6.06 m/s): swing-braking cost x6 (3.0 per 100 W -> ~2.2/s now) AND the rear-thigh
# stance drive reward (TQS6 term, per 100 W per leg, clip 150 W; weight 1.0). Velocity x2, lambda cap 0.3 / 35 %.
cd $HOME/claude_stab
tmux kill-session -t claude_tqh1 2>/dev/null; tmux kill-session -t claude_tqh1w 2>/dev/null
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqh1 | tail -1)
rm -f flc_tqh2.txt
tmux new -d -s claude_tqh2 "XT_TQH_WH1=3.0 XT_TQ_WRTD=1.0 XT_S2_VW=2.0 XT_TQH_LAM_MAX=0.3 XT_TQH_TARGET=0.35 bash tools/tqh_run.sh 150 4096 tqh2 $PWD/$R/model_925.pt"
sleep 2
tmux new -d -s claude_tqh2w "bash tools/tq1_watch.sh tqh2"
sleep 75
grep -m3 -A12 Traceback tqh2.log
grep -E "Learning iteration" tqh2.log | tail -1
grep -E "s_stats/s_(tqh_rear_thigh_swing_brake_w|rear_thigh_drive_w|r_tqh_h1|r_tq_rear_thigh_drive|r_s2_velocity):" tqh2.log | tail -5
tmux ls | grep claude_
