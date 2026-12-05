#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
HW_PKG=pkg_m38_7296 HW_SEED0=10000 nice -n 3 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py qA_m38 7.0 60 16 nominal,miss2,kp1.2,drift100,jump,tick2,realsag,kp1.2kd1.2 dash,push,brake,un4 34 > hw2/qA_m38.out 2>&1
HW_PKG=pkg_m38_7296 HW_SEED0=10000 nice -n 3 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py qD_m38 7.0 60 16 miss2push push 34 > hw2/qD_m38.out 2>&1
echo QM38_EXIT > day1/qual_m38.done
