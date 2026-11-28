#!/usr/bin/env bash
# Local: training series so far of an Objective E run. Usage: e_peek.sh <run> [every]
cd "D:/inter iit/collab/tools"
RN=${1:?run}
bash mars_cmd.sh "cd claude_stab; ~/venvs/dhav/bin/python tools/d5_series.py $RN.log ${2:-30}; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep jit | tail -3 | tr '\n' ' '" > e_peek_$RN.txt 2>&1
grep -a "^update\|kl_ppo\|jbc_grad_ratio\|d2_rmse_sprint\|^e_lim\|^e_speed\|^e_trk\|^e_fa\|e_wheel_ex\|e_sprint_vx\|e_share9\|e_lam9\|e_sprint_wheel_over\|e_sprint_fa\|e_sprint_track\|e_parity\|fell_over\|k4_abs\|k5_wz\|model_" e_peek_$RN.txt | cut -c1-170
