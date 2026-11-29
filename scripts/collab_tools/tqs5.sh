#!/usr/bin/env bash
# TQS5 (26 Nov, the team lead: 6.3+ held, >= 95 % roughly <= 35 % of the time, no long stretches at the limit).
# Wheel-cap test on tqs4 @850: cap 40 rad/s puts every joint near the ~35 % line (wheel 22 %, thigh 17-29 %, calf 34-38 %)
# but held speed 6.38 -> 6.05 (policy never trained with capped wheels). So train WITH the cap: wheel targets clipped to
# +-40 rad/s in the training action path (deploy.yaml untouched), requested-target cost above 40 (weight 1.0) so the raw
# action learns to stay there too, torque costs back to x1 (x2-x3 collapsed speed in TQS3 / TQS4), sustained cost on.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqs4 | tail -1)
INIT_CK=$PWD/$R/model_850.pt XT_S_WREQ=1.0 XT_S_REQTH=40 XT_S_CLIP_OVR=40 \
XT_TQW_MS=1.0 XT_TQW_WS=1.0 XT_TQW_MV=10.0 XT_TQW_WV=10.0 XT_TQW_MR=2.0 XT_TQW_WR=2.0 XT_TQ_RUNU=0.98 XT_TQ_RUNFREE=2 \
bash tools/tqs_run.sh 200 4096 tqs5
