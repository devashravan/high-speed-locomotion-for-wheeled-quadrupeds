#!/usr/bin/env bash
# Local: Objective E run e4 (28 Nov, Codex 160): fix the student's wheel undershoot without changing the teacher.
# Continue e2 @1687 with e2's own teacher (rear thigh +0.06, rear knee -0.08; label wheel clamp = the exact wrapper,
# 90 % of the line, fade from 38 rad/s) but the student HINGE loosened to 94 % / 39 rad/s, so the one-sided hinge no
# longer pulls the wheel actions below the labels (e2: wheel time near the limit 1.9 % vs the teacher's 10.7 %, wheel
# 1 rad/s slower, 0.11 m/s lost at 0 ms). No ramp (same teacher as e2). 10 warm-up + 100 actor updates.
# (The front-shift teacher f3c3r8c10 failed the battery as a wrapper: obstacles 14-15 / 18 with self-collisions,
#  tools/d12_w_f3c3r8c10.txt - so the rear-only teacher is the candidate-A line.)
# Usage: d5_run_e4.sh [smoke]
export XT_E3_RUN=${XT_E4_RUN:-e4} XT_E3_ROFF=${XT_E4_ROFF:-0.06,-0.08} XT_E3_S0=1.0 XT_E3_WRAMP=1 XT_E3_ITERS=${XT_E4_ITERS:-110}
export XT_E3_WPROJ=${XT_E4_WPROJ:-0.94} XT_E3_WFADE=${XT_E4_WFADE:-39.0}
export XT_D2_E_WPROJ_T=${XT_E4_WPROJ_T:-0.90} XT_D2_E_WFADE_T=${XT_E4_WFADE_T:-38.0}
exec bash "D:/inter iit/collab/tools/d5_run_e3.sh" "$@"
