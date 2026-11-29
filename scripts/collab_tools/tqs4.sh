#!/usr/bin/env bash
# TQS4 (26 Nov, the team lead: held speed 6.3+, torque >= 95 % of the limit roughly <= 35 % of the time, and never AT / very near
# the limit for long). Resume from tqs2 @800 (6.57 m/s held). Torque costs x2 (between TQS and TQS2/3), light requested
# wheel-target cost above 42 rad/s, NEW sustained cost: consecutive policy steps at >= 98 % of the limit beyond 2 (40 ms).
cd $HOME/claude_stab
rm -rf evalhs/scripts; tar xzf evalhs.tgz -C evalhs; cp over95_table.py evalhs/
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqs2 | tail -1)
INIT_CK=$PWD/$R/model_800.pt XT_S_WREQ=0.3 XT_S_REQTH=42 \
XT_TQW_MS=2.0 XT_TQW_WS=2.0 XT_TQW_MV=20.0 XT_TQW_WV=20.0 XT_TQW_MR=2.0 XT_TQW_WR=2.0 XT_TQ_RUNU=0.98 XT_TQ_RUNFREE=2 \
bash tools/tqs_run.sh 200 4096 tqs4
