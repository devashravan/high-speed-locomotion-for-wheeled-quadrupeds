#!/usr/bin/env bash
# What xTerra's original commit says about decimation / dt / command limits / wheel constants.
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
git show 7f3f6fb --stat | head -5
echo "--- submission/deploy.yaml (original)"
git show 7f3f6fb:submission/deploy.yaml | grep -n -A3 "policy_dt\|decimation\|sim_dt\|lin_vel_x\|lin_vel_y\|ang_vel_z\|history_size\|history_length"
echo "--- constants (original): wheel / damping / decimation"
git show 7f3f6fb:xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py | grep -n -i "WHEEL_\|damping\|no_load\|MAX_SPEED\|effort\|saturation\|velocity_limit" | head -40
echo "--- MODEL_CARD (original) limitations"
git show 7f3f6fb:submission/MODEL_CARD.md | head -60
