#!/usr/bin/env bash
# Local: POSTURE run p2 (28 Nov, the team lead "Yes, train"): distil the mid / low speed posture teacher m3 into the working
# base p1 @2080. Teacher = tools/pwrap.py wrappers on p1 @2080 (Mars ckpt/pkg_ps_m3):
#   below command 4 (in 0.5 -> 1, out 3.5 -> 4.5): front calf +0.10, front thigh -0.05, front hips out 0.03 rad
#   commands 3.5 -> 5.5 (in 3.5 -> 4, out 5 -> 5.5): hips out front 0.04 / rear 0.02 rad
# Teacher numbers (3 seeds): cruise pitch +3.3..+4.3 -> +1.2..+1.7 deg at commands 1-3.5, launch dip 3.0 on every seed
# at commands 1-4, tracks 359-383 / 362-391 at commands 2-5, battery 86 / 86 / 86; cost 0.05-0.18 m/s at commands 1-4.5.
#   start = parent (hold target) = p1 @2080; teacher labels (all 16 outputs, weight 1) on every row with the forward
#   command between 0.5 and 5.5 on all terrains, ramped in over 30 updates; sprint rows (>= 5.5) and standing held to
#   p1 at weight 1, the rest 0.01. No leg offsets, no wheel hinge, no flat mask. LR 2e-5; 10 warm-up + 150 updates.
# Usage: d5_run_p2.sh [smoke]
RN=${XT_P2_RUN:-p2}
cd "D:/inter iit/collab/tools"
P1=$(bash mars_cmd.sh 'ls $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p1/model_2080.pt' | tr -d '\r')
[ -n "$P1" ] || { echo "p1 @2080 checkpoint not found on Mars"; exit 1; }
export XT_D2_INIT=$P1 XT_D2_ANCHOR=$P1
export XT_D2_ITERS=${XT_P2_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.2 XT_D2_TURN_PARENT=1 XT_D2_WFREE=0.2
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_P_JIT=${XT_P2_TEACHER:-/home/mars/claude_stab/ckpt/pkg_ps_m3/model_jit.pt} XT_D2_P_RAMP=30 XT_D2_P_W=1.0
export XT_D2_P_CX=0.5 XT_D2_P_CXMAX=5.5
export XT_D2_NOWATCH=1
unset XT_D2_E_ROFF XT_D2_E_FLAT XT_D2_NOANCHOR1
if [ "${1:-}" = smoke ]; then
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -2 | cut -c1-200
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:" d2smoke.log | cut -c1-300; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; grep -a "d2_rmse_pteach\|d2_frac_pteach" d2smoke.log | tail -3 | cut -c1-120; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_p2.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO\|pteach" d5_smoke_p2.txt | cut -c1-300; grep -a "^update\|kl_ppo\|jbc_grad_ratio" d5_smoke_p2.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
