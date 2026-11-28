#!/usr/bin/env bash
# Arm21SX smoke (26 Nov): 13 updates on 1024 envs (10 warm-up + 3 PPO), then diagnostics.
cd $HOME/claude_stab
XT_SX_N=2e4 timeout 900 bash tools/sx_run.sh 13 1024 sxsmoke
grep -m3 -A16 "Traceback" sxsmoke.log | head -40
grep -E "\[SX\]|action std" sxsmoke.log | head
grep -E "sx_hi|sx_ratio|s_stats/s_(vx|vcmd|sprint_frac|cohort_frac|flight_phi|rear_duty|hip_out|stance_at|lift_per|r_sx|r_s2_velocity|r_s_flight|r_a20g_track|r_nose)|Learning iteration|mean value loss" sxsmoke.log | tail -24
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_sxsmoke
