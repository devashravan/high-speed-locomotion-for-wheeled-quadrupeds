#!/usr/bin/env bash
# Local: POSTURE run p1 (28 Nov, the team lead "Yes, train"): distil the sprint-posture teacher em3w (tools/pwrap.py wrapper
# of e6 @2000: front knees -0.18 / front thigh +0.03 rad, hips out 0.02, capped pitch feedback on leg length, wheels
# +1 rad/s with fade 38.8-39.8; gated by command 5 -> 6 and wheel speed 30 -> 36 rad/s) into e6 @2000.
#   start = parent (hold target) = e6 @2000; teacher labels on every row commanded > 5 m/s (all 16 outputs, weight 1,
#   ramped in over 30 updates); every other row held to e6 as in e2 / e3 (turn / free rows at 0.2, rest 0.01).
#   No inherited leg offsets, no wheel hinge, no flat mask (Codex 167). LR 2e-5; 10 warm-up + 150 actor updates.
# Teacher numbers: dash 6.062, nose-up 2.0 deg, spacing 378 / 293, tracks 377 / 367, battery 87 / 85 / 84.
# Usage: d5_run_p1.sh [smoke]
RN=${XT_P1_RUN:-p1}
L=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed
E6=$L/2026-11-28_07-28-47_e6/model_2000.pt
export XT_D2_INIT=${XT_P1_INIT:-$E6} XT_D2_ANCHOR=$E6
export XT_D2_ITERS=${XT_P1_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.2 XT_D2_TURN_PARENT=1 XT_D2_WFREE=0.2
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_P_JIT=${XT_P1_TEACHER:-/home/mars/claude_stab/ckpt/pkg_ps_em3w/model_jit.pt} XT_D2_P_RAMP=${XT_P1_RAMP:-30} XT_D2_P_W=1.0
export XT_D2_NOWATCH=1
unset XT_D2_E_ROFF XT_D2_E_FLAT XT_D2_NOANCHOR1
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:" d2smoke.log | cut -c1-400; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; grep -a "d2_rmse_pteach\|d2_frac_pteach" d2smoke.log | tail -6 | cut -c1-120; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_p1.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO\|pteach" d5_smoke_p1.txt | cut -c1-400; grep -a "^update\|kl_ppo\|jbc_grad_ratio\|d2_rmse_sprint_legs\|e_sprint_vx" d5_smoke_p1.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
