#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
F=nominal,miss2,tick2,drift100,jump,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt
HW_PKG=pkg_m36b_f04 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py ff_m36b_f04 6.5,7.0 12 14 $F dash,push,brake,un4 34 > hw2/ff_m36b_f04.out 2>&1
HW_PKG=pkg_m36b_f03 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py fr_m36b_f03 6.5,7.0 12 14 nominal,miss2,kp1.2,drift100 dash 34 > hw2/fr_m36b_f03.out 2>&1
echo F04_EXIT > day1/f04full.done
