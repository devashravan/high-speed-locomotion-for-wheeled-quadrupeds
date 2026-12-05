#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
until [ -f day1/qual2.done ]; do sleep 30; done
HW_PKG=pkg_m36b_6997 HW_SEED0=10000 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py qP2_m36b 7.0 60 24 miss2,kp1.2,drift100,jump dash,push,brake,un4 34 > hw2/qP2_m36b.out 2>&1
echo QP2_EXIT > day1/qpar.done
