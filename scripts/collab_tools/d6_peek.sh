#!/usr/bin/env bash
# Local: training series so far of a D.6 run (D.6 rows only). Usage: d6_peek.sh <run> [every]
cd "D:/inter iit/collab/tools"
RN=${1:?run}
bash mars_cmd.sh "cd claude_stab; ~/venvs/dhav/bin/python tools/d5_series.py $RN.log ${2:-20}; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep jit | tr '\n' ' '" > d6_peek_$RN.txt 2>&1
grep -a "^update\|kl_ppo\|d2_rmse_sprint_legs\|d_scrub\|d_dwell\|d_guard\|d_yaw \|d6_\|sprint_scrub_mps\|sprint_lifts\|k5_wz\|k4_abs\|fell_over\|falls/flat\|model_" d6_peek_$RN.txt | cut -c1-190
