#!/usr/bin/env bash
# R3D1 smoke (26 Nov): 13 updates on 1024 envs (10 warm-up + 3 PPO), then diagnostics.
cd $HOME/claude_stab
XT_SX_N=2e4 timeout 900 bash tools/r3d1_run.sh 13 1024 r3d1smoke
grep -m3 -A16 "Traceback" r3d1smoke.log | head -40
grep -E "\[FL\]|action std" r3d1smoke.log | head
grep -E "fl_ceiling|fl_phi|fl_vx|s_stats/s_(vx|vcmd|sprint_frac|flight_phi|stance_at|lift_per|fz_max|fz_over_ref|wheel_over40|r_s2_velocity|r_s_flight|r_s2_flight_extra|r_sx_stance|r_s_impact|r_a20g_track|r_nose_down|r_s_overspeed)|Learning iteration|mean value loss" r3d1smoke.log | tail -24
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_r3d1smoke
