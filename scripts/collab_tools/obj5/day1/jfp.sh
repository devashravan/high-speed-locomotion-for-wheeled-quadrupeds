#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
F=nominal,miss2,tick2,drift100,jump,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt
for v in m36b_jo08 m36b_jo06; do
  HW_PKG=pkg_$v nice -n 5 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py jfp_$v 6.5,7.0 12 12 $F dash,push,brake,un4 34 > hw2/jfp_$v.out 2>&1
done
echo JFP_EXIT > day1/jfp.done
