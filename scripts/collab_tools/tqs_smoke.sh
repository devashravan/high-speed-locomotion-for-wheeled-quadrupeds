#!/usr/bin/env bash
# TQS smoke (26 Nov): 12 updates on 1024 envs (critic warm-up), then the torque-share and reward-rate audit.
cd $HOME/claude_stab
rm -f flc_tqssmoke.txt
timeout 900 bash tools/tqs_run.sh 12 1024 tqssmoke
grep -m3 -A16 "Traceback" tqssmoke.log | head -40
grep -E "s_stats/s_(vx|vcmd|flight_phi|tq_over95|r_tq|r_s2_velocity|r_s_flight|r_sx_stance|r_s_impact)|Learning iteration" tqssmoke.log | tail -22
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tqssmoke
