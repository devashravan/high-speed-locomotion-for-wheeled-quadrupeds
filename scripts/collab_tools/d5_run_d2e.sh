#!/usr/bin/env bash
# Local: Objective D2 run d2e (27 Nov 23:20, the team lead: "only fix these" = the knee past its straight stop in turns at
# 4-6 m/s and the front wheels tucked behind the hip at 4 m/s; everything else goes to LEFT_FOR_LATER.md).
# From d2b @1240 (the D candidate; holds unchanged: b1d_1076 on sprint / standstill). 10 warm-up + 150 actor updates,
# LR 2e-5 (as d2b). Changes against d2b:
#   knee:  d_calf weight 1 -> 4, margin 0.10 -> 0.15 rad; turn practice moved to where it happens: gentle turns now
#          at 2.0-5.5 m/s (was 0.3-4.5), hard turns 5.5-7 kept, turns 50 % of the cohort; the weak hold toward the
#          parent on gentle turns 0.1 -> 0.02 (the parent itself goes 2.4 deg past the stop at 4 m/s)
#   tuck:  d_tuckx weight 2 -> 3, the allowed set-back of the front axle 100 -> 60 mm, band 2.0-5.2 m/s (was 2.0-4.5),
#          and the tuck / track terms now also count while turning
#   the overshoot-under-delay term of d2c / d2d is OFF (deferred)
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_21-42-19_d2b/model_1240.pt
export XT_D2_ITERS=160 XT_D2_LR=2e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.05,0.05,0.20,0.20,0.30,0.20 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.02
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
bash "D:/inter iit/collab/tools/d5_launch.sh" d2e "$@"
