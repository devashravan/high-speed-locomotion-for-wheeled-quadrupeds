#!/usr/bin/env bash
# Local: Objective E run e1 (28 Nov night; the team lead's brief: speed INSIDE the motor limits; plan with Codex 155 / 156).
# From the base d2g @1528, D2 task with d2g's settings and holds, 10 warm-up + 240 actor updates, LR 2e-5. New:
#   motor-limit budget as dual multipliers on substep requests (95 % <= 30 % of the time, 98.5 % <= 0.5 %, per motor),
#   wheel overspeed cost above 40 rad/s, on flat unloaded straight rows commanded >= 3 m/s        (XT_D2_E_*)
#   wheel request bound from the observation (94 % of the wheel line, motoring faded 39 -> 39.8 rad/s) on the hold
#   targets and as a hinge on the student's wheel actions on every row
#   straight sprint hold 1.0 -> XT_E1_WSPRINT (0.05) so the sprint can be re-optimised; speed reward min(vx, c) / c and
#   stance floors (same-side fore-aft >= 282 mm, track >= 333 mm = the base's dash values) on the sprint rows
#   sprint cohort 25 -> 40 % of the flat rows. The D.6 terms are off.
# Usage: d5_run_e1.sh [smoke]      XT_E1_RUN names the run (default e1); XT_E1_* override the E settings
RN=${XT_E1_RUN:-e1}
export XT_D2_INIT=${XT_E1_INIT:-/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-28_01-35-09_d2g/model_1528.pt}
export XT_D2_ITERS=${XT_E1_ITERS:-250} XT_D2_LR=${XT_E1_LR:-2e-5} XT_D2_SFRAC=${XT_E1_SFRAC:-0.4} XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.02
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=${XT_E1_WSPRINT:-0.2} XT_D2_WSPRINT_HIP=${XT_E1_WSPRINT_HIP:-1.0} XT_D2_E_WRAMP=${XT_E1_WRAMP:-60}
# teacher = the wrapper-search winner (tools/ws_w2.txt a90f38rt6c5: wheel requests <= 90 % of the line, motoring faded
# 38 -> 39.8 rad/s, rear thigh +0.06 rad, rear knee -0.05 rad: peak 6.066 / 6.046, wheels 19.5 %, max 39.7 rad/s)
export XT_D2_E_ON=1 XT_D2_E_WPROJ=${XT_E1_WPROJ:-0.90} XT_D2_E_WFADE=${XT_E1_WFADE:-38.0} XT_D2_E_WPROJ_W=${XT_E1_WPROJ_W:-0.2}
export XT_D2_E_ROFF=${XT_E1_ROFF:-0.06,-0.05}
export XT_D2_E_W_SPEED=${XT_E1_W_SPEED:-2.0} XT_D2_E_W_FA=${XT_E1_W_FA:-2.0} XT_D2_E_W_TRK=${XT_E1_W_TRK:-2.0}
export XT_D2_E_B95=${XT_E1_B95:-0.30} XT_D2_E_B985=${XT_E1_B985:-0.005} XT_D2_E_W_OVER=${XT_E1_W_OVER:-2.0}
export XT_D2_NOWATCH=1
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:\|\[E1\]" d2smoke.log | cut -c1-520; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_e1.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO\|\[E1\]" d5_smoke_e1.txt | cut -c1-520; grep -a "^update\|^e_lim\|e_parity\|e_substeps\|e_sprint_vx\|e_share95\|e_lam9\|e_sprint_c95_wheel\|d2_rmse_sprint_legs\|kl_ppo" d5_smoke_e1.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
