#!/usr/bin/env bash
# Local: Objective E run e3 = candidate A, second pass (28 Nov). e2 copied the rear-shift teacher but its wheels ended
# MORE conservative than the teacher's (time >= 95 %: 1-2 % vs 10.7 %, wheel max 38.3-39.0 vs 39.9 rad/s), so at 0 ms
# it reached 5.93 against the teacher's 6.04 (6.07 against 6.11 at 30 ms). e3 continues from e2 @1687 with
#   the faster LEGAL teacher of the fine search (tools/ws_w6.txt f3c3r8c10 on 1528: rear thigh +0.08, rear knee -0.10,
#   front thigh +0.03, front knee -0.03 rad: peak 6.140 / 6.159, gaps 269.1 / 191.7 mm, no self-contact, front track
#   346 mm, wheel max 39.8 rad/s, time >= 95 %: wheel 11.0 %, knee 32.6 %, thigh 18.6 %)
#   a slightly looser wheel bound for the STUDENT (94 % of the line, fade from 39 rad/s) to offset its undershoot
# Parent (hold target) = d2g @1528 on every row, as in e2; ramp continues from 0.7; 10 warm-up + 150 actor updates.
# Usage: d5_run_e3.sh [smoke]
RN=${XT_E3_RUN:-e3}
L=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed
export XT_D2_INIT=${XT_E3_INIT:-$(echo $L/2026-11-28_05-58-27_e2/model_1687.pt)} XT_D2_ANCHOR=$L/2026-11-28_01-35-09_d2g/model_1528.pt
export XT_D2_ITERS=${XT_E3_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=${XT_E3_WTURN:-0.2} XT_D2_TURN_PARENT=1 XT_D2_WFREE=${XT_E3_WFREE:-0.2}
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0 XT_D2_E_WRAMP=${XT_E3_WRAMP:-30} XT_D2_E_S0=${XT_E3_S0:-0.7}
export XT_D2_E_ON=1 XT_D2_E_WPROJ=${XT_E3_WPROJ:-0.94} XT_D2_E_WFADE=${XT_E3_WFADE:-39.0} XT_D2_E_WPROJ_W=0.2
export XT_D2_E_ROFF=${XT_E3_ROFF:-0.08,-0.10,0.03,-0.03}
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_NOWATCH=1
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a "TrackBCPPO:" d2smoke.log | cut -c1-400; grep -a -A14 "Traceback" d2smoke.log | tail -18 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_e3.txt 2>&1
  grep -a "exit\|Traceback\|Error\|TrackBCPPO" d5_smoke_e3.txt | cut -c1-400; grep -a "^update\|kl_ppo\|jbc_grad_ratio\|d2_rmse_sprint_legs\|e_sprint_vx\|e_share95_wheel" d5_smoke_e3.txt | cut -c1-175
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
