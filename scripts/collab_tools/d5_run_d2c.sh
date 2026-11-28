#!/usr/bin/env bash
# Local: third Objective D2 iteration, d2c (27 Nov; Codex 147: single focus = overshoot under action delay).
#   starts from d2b @1240 (hold targets unchanged: b1d_1076 / a1e_919); 10 warm-up + 50 actor updates at LR 1e-5;
#   d2b's cohort, mix and weights; the only change: d_over also acts on every unloaded, non-dash, non-exam straight row
#   commanded 1.5-4.5 m/s that runs with an action delay (weight 2 / 3 / 4 at 10 / 20 / 30 ms), cost z^2 then 2 z - 1.
#   Why: d2b@1240 runs +0.19..+0.39 m/s fast at commands 1.5-3.5 with 20 ms and +0.33..+0.68 with 30 ms
#   (1076: +0.06..+0.18 and +0.14..+0.24).
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_21-42-19_d2b/model_1240.pt
export XT_D2_ITERS=60 XT_D2_LR=1e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.25,0.20,0.10,0.15,0.20,0.10 XT_D2_W_LIN=1.0 XT_D2_W_TUCKX=2.0 XT_D2_OVER_WIDE=1
bash "D:/inter iit/collab/tools/d5_launch.sh" d2c "$@"
