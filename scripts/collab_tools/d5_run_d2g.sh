#!/usr/bin/env bash
# Local: Objective D2 run d2g (28 Nov 01:10, the team lead "Yes, train it") = d2f's knee + tuck settings plus the braking fix.
# Why (tools/d13_fall.txt): a command step from a 6 m/s sprint straight into reverse makes every policy brake at
# 9-12 m/s2 and pitch 9-24 deg nose-down (1076 up to 17.8 deg); d2f @1350 / @1399 go over.
# From d2f @1399 (holds unchanged: b1d_1076 on straight sprint and at zero command); 10 warm-up + 120 actor updates,
# LR 2e-5. Added to d2f:
#   speed-tracking terms follow a reference that comes down at 3.5 m/s2 (XT_D2_RAMP_DEC) instead of the command step
#   d_brake 2.0: being more than 0.15 m/s ahead of that ramp;  d_pitch 2.0: nose-down pitch beyond 8 deg while slowing
#   hard-stop practice: rows above 3.5 m/s at a resample get reverse / slow / zero half of the time; 40 % of the
#   sprint-cohort rows get a second command after 3.5-5.5 s; reverse 15 % and slow 10 % of the new commands again
# Usage: d5_run_d2g.sh [smoke]   (smoke = 256 envs, 13 updates, same settings)
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-27_23-23-52_d2f/model_1399.pt
export XT_D2_ITERS=130 XT_D2_LR=2e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.02
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a -A12 "Traceback" d2smoke.log | tail -16 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_d2g.txt 2>&1
  grep -a "exit\|Traceback\|Error" d5_smoke_d2g.txt; grep -c . d5_smoke_d2g.txt
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" d2g "$@"
