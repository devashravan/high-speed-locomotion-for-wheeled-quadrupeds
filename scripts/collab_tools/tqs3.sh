#!/usr/bin/env bash
# TQS3 (26 Nov): TQS2 cut thigh shares (eval 56 -> 47 % at 7 m/s) but the wheels stay ~45-51 % with u_req p99 exactly
# 1.61 = kd 0.5 / DC slope 0.311: a wheel target near 45 rad/s ALWAYS over-requests as the (airborne) wheel spins up.
# Resume from tqs2 @825, torque costs x3 as TQS2, plus the requested-wheel-target cost above 40 rad/s (weight 1.0).
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqs2 | tail -1)
INIT_CK=$PWD/$R/model_825.pt XT_S_WREQ=1.0 XT_S_REQTH=40 \
XT_TQW_MS=3.0 XT_TQW_WS=3.0 XT_TQW_MV=30.0 XT_TQW_WV=30.0 bash tools/tqs_run.sh 200 4096 tqs3
