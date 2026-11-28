#!/usr/bin/env bash
# Local: Objective D2 run d2f (27 Nov 23:45) = d2e's settings + the knee penalty where the problem really is.
# Finding (tools/d10_knee.txt): on 1076 and on d2b @1240 the REAR knees are past the straight stop 40-48 % of the time
# in plain straight running at a 4 m/s command (25 % at 5, 8 % in the sprint), wheel on the ground; in turns it is the
# same thing. d2e charged the knee only while turning, so it was stopped at update ~85 and replaced by this run.
# From d2b @1240; 10 warm-up + 150 actor updates at LR 2e-5; holds unchanged (b1d_1076 on straight sprint >= 5.5).
#   knee: d_calf weight 4, margin 0.15 rad, on EVERY moving row except the held straight sprint, charged on the
#         predicted angle q + 0.02 s x straightening speed (Codex 148)
#   tuck: d_tuckx weight 3, allowed set-back 60 mm, band 2.0-5.2 m/s, also while turning (as d2e)
#   practice: low 25 %, mid 30 %, gentle turns (2.0-5.5 m/s) 20 %, hard turns 15 %, reverse / creep 5 % each
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_21-42-19_d2b/model_1240.pt
export XT_D2_ITERS=160 XT_D2_LR=2e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.05,0.05,0.25,0.30,0.20,0.15 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.02
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
bash "D:/inter iit/collab/tools/d5_launch.sh" d2f "$@"
