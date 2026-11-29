#!/usr/bin/env bash
# Local: Objective D.6 trial run d6a (28 Nov, the team lead "Yes, go"; plan agreed with Codex 150 / 151).
# From the base d2g @1528, D2 task, every d2g setting and every hold kept; 10 warm-up + 150 actor updates, LR 2e-5.
# Added, only on D-cohort turn rows commanded >= 5 m/s with |wz| >= 0.3 (these rows carry no BC hold):
#   d_scrub (loaded wheels sliding sideways beyond the dash's own 0.08 m/s), d_dwell (a wheel that stays loaded longer
#   than 0.4 s), d_guard (linear yaw + forward progress, so turning less or slowing never pays)
# Hard-turn commands now vx U(5, 7), |wz| U(0.3, 1), and 30 % of the cohort instead of 10 % (taken from reverse / creep /
# low / mid / gentle turns: 0.10 0.10 0.15 0.20 0.15).
# No automatic dash screen (XT_D2_NOWATCH): tools/d20_screen.sh screens the named checkpoints.
# Usage: d5_run_d6a.sh [smoke]   (smoke = 256 envs, 13 updates, same settings)
RN=${XT_D6_RUN:-d6a}
export XT_D2_INIT=/home/mars/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-28_01-35-09_d2g/model_1528.pt
export XT_D2_ITERS=${XT_D6_ITERS:-160} XT_D2_LR=2e-5 XT_D2_SFRAC=0.25 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.10,0.10,0.15,0.20,0.15,0.30 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.02
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=${XT_D6_STOP_FRAC:-0.5} XT_D2_SPRINT_SHORT=0.4
export XT_D2_HARD_VX=5.0,7.0 XT_D2_HARD_WZ=0.3,1.0 XT_D2_D6_VX=5.0
export XT_D2_W_SCRUB=${XT_D6_SCRUB:-0.5} XT_D2_W_DWELL=${XT_D6_DWELL:-0.3} XT_D2_W_GUARD=${XT_D6_GUARD:-1.0}
export XT_D2_NOWATCH=1
if [ "${1:-}" = smoke ]; then
  cd "D:/inter iit/collab/tools"
  bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_series.py || exit 1
  PASS=$(env | grep "^XT_D2_" | tr "\n" " ")
  bash mars_cmd.sh "rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; $PASS bash claude_stab/tools/d5_go.sh smoke" 2>&1 | grep -v "already patched" | tail -3
  for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break; sleep 15; done
  bash mars_cmd.sh 'cd claude_stab; grep -a "d2smoke exit" d2smoke.log; grep -a -A12 "Traceback" d2smoke.log | tail -16 | cut -c1-200; ~/venvs/dhav/bin/python tools/d5_series.py d2smoke.log 1 | cut -c1-200; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke' > d5_smoke_d6a.txt 2>&1
  grep -a "exit\|Traceback\|Error" d5_smoke_d6a.txt; grep -a "d_scrub\|d_dwell\|d_guard\|d6_\|sprint_scrub\|sprint_lifts\|sprint_wheel\|k6_\|d2_rmse_sprint_legs\|^update" d5_smoke_d6a.txt | cut -c1-170
  exit 0
fi
bash "D:/inter iit/collab/tools/d5_launch.sh" "$RN" "$@"
