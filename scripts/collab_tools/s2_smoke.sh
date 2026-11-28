#!/usr/bin/env bash
# Arm21S2 smoke (26 Nov): 13 updates on 1024 envs (10 warm-up + 3 PPO), then diagnostics.
cd $HOME/claude_stab
timeout 900 bash tools/s2_run.sh 13 1024 s2smoke
grep -m3 -A16 "Traceback" s2smoke.log | head -40
grep -E "action std|s_stats/s_(vx|vcmd|sprint_frac|flight_phi|wheel_over40|fz_over_ref|r_s2_velocity|r_s_flight|r_a20g_track|r_track_lin_vel_y)|Learning iteration|mean value loss" s2smoke.log | tail -16
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s2smoke
