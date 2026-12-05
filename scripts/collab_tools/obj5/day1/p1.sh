#!/usr/bin/env bash
# Phase 1 completion (5 Dec): IMU tilt / lag, stale sensors, thumb ramp, joystick cells; cmd 7, W34, seeds 0-11.
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
until [ -f day1/qual2.done ]; do sleep 30; done
for p in m36b_6997 m36b_ff04; do
  HW_PKG=pkg_$p nice -n 5 $PY -W ignore hw2_sweep_new.py p1a_$p 7.0 12 18 imu_p2,imu_pm2,imu_r2,imu_lp10,imu_lp20,imu_mix,obslag20,ramp1 dash,push,brake,un4 34 > hw2/p1a_$p.out 2>&1
  HW_PKG=pkg_$p nice -n 5 $PY -W ignore hw2_sweep_new.py p1b_$p 7.0 12 18 nominal,lat6,drift100 yawhi,lathi,relaunch 34 > hw2/p1b_$p.out 2>&1
done
echo P1_EXIT > day1/p1.done
