#!/usr/bin/env bash
# 5 Dec 19:45 (the team lead: "test d1b first"): teammate's d1b @199 (speed fine-tune of m36b) through the same gates as m38.
#  qA: fresh seeds 10000-10059, cmd 7, W34, 8 factors x 4 tasks (identical to qA_m38 -> paired)
#  fr: in-scope teammate-suite cells (drift 6-30, 5 % misses, wet grass, grip step) x dash / un4, seeds 10000-10035
#  sk: skills (zero5) seeds 0-11, W34 (same as sk_m38 / sk_m39 / sk_m40)
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
HW_PKG=pkg_d1b_199 HW_SEED0=10000 nice -n 5 $PY -W ignore hw2_sweep_new.py qA_d1b 7.0 60 22 nominal,drift100,kp1.2,tick2,jump,miss2,kp1.2kd1.2,realsag dash,push,brake,un4 34 > hw2/qA_d1b.out 2>&1
HW_PKG=pkg_d1b_199 HW_SEED0=10000 nice -n 5 $PY -W ignore hw2_sweep_new.py fr_d1b 7.0 36 22 drift630,tick5,mu02,mustep dash,un4 34 > hw2/fr_d1b.out 2>&1
export Z5_PY=$PY Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=16 MUJOCO_GL=egl PYTHONUTF8=1
nice -n 5 $PY -W ignore zero5.py run sk_d1b=$HOME/claude_stab/ckpt/pkg_d1b_199 0-11 34 > day1/skills_d1b.log 2>&1
echo D1B_EXIT > day1/d1b_check.done
