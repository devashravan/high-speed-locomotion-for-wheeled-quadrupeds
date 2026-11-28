#!/usr/bin/env bash
# TQS2 (26 Nov): TQS shares barely moved in ~50 PPO updates (training calf 20 -> 19 %, thigh 23 -> 19 %, wheel 28 -> 29 %;
# eval thigh / wheel ~50 % at 7 m/s) while speed held (6.62). Resume from tqs @775 with the torque costs x3.
cd $HOME/claude_stab
INIT_CK=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_16-24-06_tqs/model_775.pt \
XT_TQW_MS=3.0 XT_TQW_WS=3.0 XT_TQW_MV=30.0 XT_TQW_WV=30.0 bash tools/tqs_run.sh 200 4096 tqs2
