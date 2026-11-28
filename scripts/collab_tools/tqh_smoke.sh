#!/usr/bin/env bash
# TQW-H0 smoke (26 Nov): 22 updates on 1024 envs from TQW Stage A @750 (20 critic warm-up + 2 PPO), reward audit.
cd $HOME/claude_stab
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqwa | tail -1)
rm -f flc_tqhsmoke.txt
timeout 1200 bash tools/tqh_run.sh 22 1024 tqhsmoke $PWD/$R/model_750.pt
grep -m3 -A16 "Traceback" tqhsmoke.log | head -40
grep -E "s_stats/s_(vx|vcmd|flight_phi|tqh_|r_tqh|r_tq_mv|r_tq_wv|r_s2_velocity|r_s_flight|r_s_impact_total|r_sx_stance)|Learning iteration" tqhsmoke.log | tail -30
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqhsmoke
