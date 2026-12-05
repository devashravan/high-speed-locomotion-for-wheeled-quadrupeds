#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
for v in m36b_jo06 m36b_jo10 m36b_jo15 m36b_jf; do
  HW_PKG=pkg_$v nice -n 5 $HOME/venvs/dhav/bin/python -W ignore hw2_sweep_new.py jt_$v 6.5,7.0 12 8 nominal,miss2 dash,un4 34 > hw2/jt_$v.out 2>&1
done
echo JT_EXIT > day1/joff_test.done
