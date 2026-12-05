#!/usr/bin/env bash
# Day-1 chain (Mars): after Screen A, rerun the overspeed / mixed rows for m36b (evaluator fixed), then check m37a.
H=$HOME/claude_stab; O=$H/obj5; PY=$HOME/venvs/dhav/bin/python
until grep -q D1A_EXIT $O/hw2/d1A.out 2>/dev/null; do sleep 30; done
cd $O
F2=osf05,osf1,osf1rk,osf1lat6,real,realsag
$PY -W ignore hw2_sweep.py d1A2 6.5,7.0 12 20 $F2 dash,push,brake,un4 34 > hw2/d1A2.out 2>&1
echo A2_EXIT >> hw2/d1A2.out
FC=nominal,miss2,tick2,drift100,kp1.2,kp1.2kd1.2,osf1lat6,real,realsag,weakbatt
for it in 7100 7200 7297; do
  bash $O/day1/m37_check.sh m37a $it $FC 6.5,7.0 20
done
echo CHAIN1_EXIT > $O/day1/chain1.done
