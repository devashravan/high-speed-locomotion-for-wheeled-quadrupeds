#!/usr/bin/env bash
# Local: TRACKING run p3 (28 Nov evening, the team lead "Yes, train tracking"): distil the tracking teacher cm2 into the
# working base p2 @2160. Teacher = p2 @2160 fed command + bump(command) in every history frame (tools/pwrap.py cmap,
# Mars ckpt/pkg_ps_cm2): cmap=1.5:0/2:0.10/2.5:0.22/3:0.57/3.5:0.63/4:0.49/4.5:0.31/5:0.12/5.5:0.10/6.2:0
# Teacher numbers (3 seeds): speed at commands 2 / 2.5 / 3 / 3.5 / 4 / 4.5 / 5 / 5.5 = 2.02 / 2.55 / 2.97 / 3.49 / 4.00 /
# 4.52 / 4.98 / 5.52 (p2 1.92 / 2.38 / 2.73 / 2.95 / 3.32 / 4.01 / 4.80 / 5.42), launch dip 3.0-3.7, battery 87 / 86 / 87,
# obstacle wheel gap 180.9, self-contact 0.
#   start = parent (hold target) = p2 @2160; teacher labels (all 16 outputs, weight 1) on every row with the forward
#   command between 0.5 and 6.3 on all terrains, ramped in over 30 updates. The bump is zero below 1.5 and above 6.2, so
#   on 0.5-1.5 and 6.2-6.3 the label IS the parent (weight-1 hold of p2's low-speed posture); sprint rows above 6.3 and
#   standing are held to p2 at weight 1 by the usual lanes, the rest at 0.2. No leg offsets, no wheel hinge, no flat
#   mask. LR 2e-5; 10 warm-up + 150 updates. Same recipe as p2 (d5_run_p2.sh) except start / parent / teacher / band.
# Usage: d5_run_p3.sh [smoke]
RN=${XT_P3_RUN:-p3}
cd "D:/inter iit/collab/tools"
P2=$(bash mars_cmd.sh 'ls $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p2/model_2160.pt' | tr -d '\r')
[ -n "$P2" ] || { echo "p2 @2160 checkpoint not found on Mars"; exit 1; }
export XT_D2_INIT=$P2 XT_D2_ANCHOR=$P2
export XT_D2_ITERS=${XT_P3_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.2 XT_D2_TURN_PARENT=1 XT_D2_WFREE=0.2
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_P_JIT=${XT_P3_TEACHER:-/home/mars/claude_stab/ckpt/pkg_ps_cm2/model_jit.pt} XT_D2_P_RAMP=30 XT_D2_P_W=1.0
export XT_D2_P_CX=0.5 XT_D2_P_CXMAX=6.3
export XT_D2_NOWATCH=1
unset XT_D2_E_ROFF XT_D2_E_FLAT XT_D2_NOANCHOR1
if [ "${1:-}" = smoke ]; then
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -2 | cut -c1-200
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:" d2smoke.log | cut -c1-300; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; grep -a "d2_rmse_pteach\|d2_frac_pteach" d2smoke.log | tail -3 | cut -c1-120; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_p3.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO\|pteach" d5_smoke_p3.txt | cut -c1-300; grep -a "^update\|kl_ppo\|jbc_grad_ratio" d5_smoke_p3.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
