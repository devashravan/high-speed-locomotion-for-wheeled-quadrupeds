#!/usr/bin/env bash
# Local: Objective E run e2 = CANDIDATE A (28 Nov, Codex 159): plain distillation of the wheel-compliant wrapper
# teacher into the policy. Finding (tools/p3_duty.txt): on true time the wrapper "wheel requests <= 90 % of the wheel
# line + fade from 38 rad/s + small rear-leg shift" on 1528 already meets requested >= 95 % for <= 35 % of the time on
# EVERY motor at ~6.05 m/s peak with the wheels under 40 rad/s.
# From d2g @1528, parent (hold target) = d2g @1528 itself on every row; 10 warm-up + 150 actor updates, LR 2e-5:
#   sprint rows: parent + rear-leg offsets (XT_E2_ROFF, faded in with the command 5 -> 6 m/s), weight 1.0
#   wheel columns of every hold target clamped to the bound (alpha XT_E2_WPROJ, fade XT_E2_WFADE) + the hinge on the
#   student's wheel actions on rows commanded forward >= 2 m/s; everything ramped in over 60 updates
#   other rows rehearse the unwrapped parent: stand 1.0, gentle turns 0.2 (parent, not a1e_919), BC-free rows 0.2,
#   rest 0.01. No duals, no speed reward, no stance-floor rewards (the limit statistics are still logged).
# Usage: d5_run_e2.sh [smoke]
RN=${XT_E2_RUN:-e2}
P=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-28_01-35-09_d2g/model_1528.pt
export XT_D2_INIT=$P XT_D2_ANCHOR=$P
export XT_D2_ITERS=${XT_E2_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.2 XT_D2_TURN_PARENT=1 XT_D2_WFREE=0.2
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0 XT_D2_E_WRAMP=60
export XT_D2_E_ON=1 XT_D2_E_WPROJ=${XT_E2_WPROJ:-0.90} XT_D2_E_WFADE=${XT_E2_WFADE:-38.0} XT_D2_E_WPROJ_W=0.2
export XT_D2_E_ROFF=${XT_E2_ROFF:-0.06,-0.08}
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_NOWATCH=1
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:" d2smoke.log | cut -c1-400; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_e2.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO" d5_smoke_e2.txt | cut -c1-400; grep -a "^update\|kl_ppo\|jbc_grad_ratio\|d2_rmse_sprint\|d2_rmse_free\|d2_rmse_turn\|^e_lim\|e_sprint_vx\|e_share95_wheel\|d2_bc_rows" d5_smoke_e2.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
