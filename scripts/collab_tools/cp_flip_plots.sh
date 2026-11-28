#!/usr/bin/env bash
# Local: copy the command-7 steady torque-speed plots of p2 @2160 (flipped and plateau braking) from
# Desktop\torque_study into the repo so they open in the app's file pane.
S="/c/Users/acer/Desktop/torque_study"
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/torque_study_p2_braking"
mkdir -p "$D"
for law in flipped plateau; do for leg in FL RL; do
  cp "$S/p2_2160_$law/joint_stats/$leg/vx_+7.00_steady.png" "$D/${law}_${leg}_cmd7_steady.png"
done; done
cp "$S/p2_2160_flipped/joint_stats/summary.csv" "$D/flipped_joint_summary.csv"
cp "$S/p2_2160_plateau/joint_stats/summary.csv" "$D/plateau_joint_summary.csv"
ls "$D"
