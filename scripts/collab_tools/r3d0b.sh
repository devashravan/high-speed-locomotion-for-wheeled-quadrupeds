#!/usr/bin/env bash
# R3D0b (26 Nov): 40 more student-driven DAgger updates (beta 0) from the clone @679; then the checkpoint watcher.
cd $HOME/claude_stab
INIT_CK=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-26_15-13-18_r3d0/model_679.pt XT_W2A_BETA="0:40" \
  bash tools/r3d0_run.sh 40 4096 r3d0b
