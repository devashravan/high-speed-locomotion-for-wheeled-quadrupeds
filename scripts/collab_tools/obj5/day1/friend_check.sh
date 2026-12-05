#!/usr/bin/env bash
# 5 Dec 18:30: teammate's hard-constraints v1.3 (1-2 seeds per case) says m38 fails wet grass, grip step, 10-40 ms
# drifting delay and 5 % missed ticks where m36b passes. Re-run those as distributions: fresh seeds 10000-10035
# (36 / cell), cmd 7, W34, m36b / m38 / m40 paired on the same seeds.
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
for p in m36b_6997 m38_7296 m40_7296; do
  HW_PKG=pkg_$p HW_SEED0=10000 nice -n 5 $PY -W ignore hw2_sweep_new.py fr_$p 7.0 36 20 drift1040,drift630,tick5,mu02,mustep dash,un4 34 > hw2/fr_$p.out 2>&1
done
echo FR_EXIT > day1/friend_check.done
