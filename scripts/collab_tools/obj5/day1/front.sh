#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
for v in m36b_f04 m36b_f07 m36b_f04r04; do
  HW_PKG=pkg_$v nice -n 5 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py fr_$v 6.5,7.0 12 8 nominal,miss2,kp1.2,drift100 dash 34 > hw2/fr_$v.out 2>&1
done
echo FR_EXIT > day1/front.done
