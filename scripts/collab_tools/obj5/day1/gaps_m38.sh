#!/usr/bin/env bash
# 5 Dec 16:45 remaining sim2real gap checks on m38 @7296 (cmd 7, W34, dev seeds 0-11):
#  g1 = phase-1 set already run on m36b / ff04 (IMU mount tilt / filter lag, stale 20 ms frame, ramp) x 4 tasks
#  g2 = joystick cells (yaw, sideways, release + relaunch) under nominal / 6 ms / drifting delay
#  g3 = 10 kg payload and grass-friction field proxy (0.5 / 0.35 / 0.2) x 4 tasks; m36b too as the reference
#  g4 = operator mistakes: full reverse at cruise, stick past the 7.0 clip (cmd 10); m36b too
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
run() { HW_PKG=pkg_$1 nice -n 5 $PY -W ignore hw2_sweep_new.py $2 7.0 12 20 $3 $4 34 > hw2/$2.out 2>&1; }
run m38_7296 p1a_m38_7296 imu_p2,imu_pm2,imu_r2,imu_lp10,imu_lp20,imu_mix,obslag20,ramp1 dash,push,brake,un4
run m38_7296 p1b_m38_7296 nominal,lat6,drift100 yawhi,lathi,relaunch
for p in m38_7296 m36b_6997; do
  run $p g3_$p pay10,mu05,mu035,mu02 dash,push,brake,un4
  run $p g4_$p nominal,lat6 rev,over10
done
echo GAPS_EXIT > day1/gaps_m38.done
