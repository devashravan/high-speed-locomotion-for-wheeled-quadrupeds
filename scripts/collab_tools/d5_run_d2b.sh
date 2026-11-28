#!/usr/bin/env bash
# Local: second Objective D2 iteration, d2b (27 Nov). Changes against d2a, from d2a's result and Codex 146:
#   starts from d2a @1175 (hold targets unchanged: b1d_1076 / a1e_919); 10 warm-up + 150 actor updates at LR 2e-5
#   (d2a at 1e-5: sprint hold error 0.007, kl 0.003, dashes unchanged, but reverse / creep / tuck barely moved)
#   more exposure: sprint cohort 0.4 -> 0.25 of flat free envs, D cohort 0.8 -> 1.0 of the rest, plus 0.25 of the
#   unloaded random_rough free envs (no mid / hard-turn kinds there, vx <= 4); mix shifted to reverse / creep
#   d_lin +1.0 (linear speed-tracking term: the exp kernel has no gradient 0.6 m/s away from a -1 command)
#   d_tuckx 0.5 -> 2.0 (front axle went 94 -> 84 mm in d2a, the wrong way)
#   exam rows kept out of the cohort; zero-command set needs all three components < 0.05
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_21-22-22_d2a/model_1175.pt
export XT_D2_ITERS=160 XT_D2_LR=2e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.25,0.20,0.10,0.15,0.20,0.10 XT_D2_W_LIN=1.0 XT_D2_W_TUCKX=2.0
bash "D:/inter iit/collab/tools/d5_launch.sh" d2b "$@"
