#!/usr/bin/env bash
# Y2 turning experts (26 Nov, ChatGPT Round 93 Route A as the RL expert; separate expert, final model = distillation):
# Y2C (dense clearance + air-time + diagonal sync + additive placement), then Y2B, then Y2A. 210 updates each,
# lambda 5, yaw lane on all flat (1.0) and 60 % of random_rough non-dash non-standing resamples from the start.
cd $HOME/claude_stab
export XT_Y_BC=5.0 XT_Y_FLAT=1.0 XT_Y_ROUGH=0.6 XT_Y_ROUGH_AFTER=0
bash tools/y_run.sh Y2C 210 4096 y2c
bash tools/y_run.sh Y2B 210 4096 y2b
bash tools/y_run.sh Y2A 210 4096 y2a
echo Y_CHAIN_DONE >> y2a.log
