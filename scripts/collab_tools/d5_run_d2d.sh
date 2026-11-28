#!/usr/bin/env bash
# Local: fourth Objective D2 iteration, d2d (27 Nov 23:00) = d2c continued: same settings (overshoot penalty on every
# delayed straight row at 1.5-4.5 m/s), from d2c @1270, 10 warm-up + 100 actor updates at LR 1e-5.
#   Why: d2c's 50 updates cut the overshoot at 20 / 30 ms by only 15-25 % (command 3: +0.35 -> +0.29 at 20 ms, +0.62 ->
#   +0.51 at 30 ms; 1076 +0.16 / +0.21) while the training-side cost was still falling. Question: does it reach 1076's
#   level, and what does it cost at 0 ms (command 5.0 went 4.95 -> 4.75 in d2c)?
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_22-30-47_d2c/model_1270.pt
export XT_D2_ITERS=110 XT_D2_LR=1e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.25,0.20,0.10,0.15,0.20,0.10 XT_D2_W_LIN=1.0 XT_D2_W_TUCKX=2.0 XT_D2_OVER_WIDE=1
bash "D:/inter iit/collab/tools/d5_launch.sh" d2d "$@"
