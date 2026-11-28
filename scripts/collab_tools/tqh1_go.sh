#!/usr/bin/env bash
# Step 4 = TQW-H1 (26 Nov, ChatGPT Round 102): H0b settings (velocity x2, lambda cap 0.3 / target 35 %) + a cost on the
# rear thighs' NEGATIVE power while their wheel is off the ground (swing braking, ~2 x 58 W now), per 100 W, weight
# XT_TQH_WH1. From H0b @875 (6.00 m/s held; rear thighs +2 W drive / -58 W brake each).
cd $HOME/claude_stab
tmux kill-session -t claude_tqh0b 2>/dev/null; tmux kill-session -t claude_tqh0bw 2>/dev/null
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqh0b | tail -1)
rm -f flc_tqh1.txt
tmux new -d -s claude_tqh1 "XT_TQH_WH1=${WH1:-0.5} XT_S2_VW=2.0 XT_TQH_LAM_MAX=0.3 XT_TQH_TARGET=0.35 bash tools/tqh_run.sh 150 4096 tqh1 $PWD/$R/model_875.pt"
sleep 2
tmux new -d -s claude_tqh1w "bash tools/tq1_watch.sh tqh1"
sleep 75
grep -m3 -A12 Traceback tqh1.log
grep -E "Learning iteration" tqh1.log | tail -1
grep -E "s_stats/s_(tqh_rear_thigh_swing_brake_w|r_tqh_h1):" tqh1.log | tail -2
tmux ls | grep claude_
