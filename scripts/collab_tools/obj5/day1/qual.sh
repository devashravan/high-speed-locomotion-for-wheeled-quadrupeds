#!/usr/bin/env bash
# Final qualification of m36b + folded front-thigh offset -0.04 (pkg_m36b_ff04) at declared max 7.0 (Codex 266).
# Fresh seeds 10000-10059 (skills 11000-11029); frozen scoring = hw2_sweep_new.py as of 07:00 5 Dec.
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
q() { lab=$1; pkg=$2; shift 2; HW_PKG=$pkg HW_SEED0=10000 $PY -W ignore hw2_sweep_new.py $lab 7.0 60 22 "$@" > hw2/$lab.out 2>&1; }
q qA_ff04 pkg_m36b_ff04 nominal,kp1.2,realsag,miss2 dash,push,brake,un4 34
q qB_ff04 pkg_m36b_ff04 nominal,miss2,kp1.2,realsag dash,push,brake,un4 33,35
q qC_ff04 pkg_m36b_ff04 drift100,jump,kp1.2kd1.2,real,tick2,osf1lat6,weakbatt,lat6 dash,push,brake,un4 34
q qD_ff04 pkg_m36b_ff04 miss2push push 34
q qE_ff04 pkg_m36b_ff04 miss2brk brake 34
q qP_m36b pkg_m36b_6997 nominal dash,push,brake,un4 34
export Z5_PY=$PY Z5_EV=$HOME/claude_stab/rith_slope Z5_JOBS=22 MUJOCO_GL=egl PYTHONUTF8=1
$PY -W ignore zero5.py run qs_ff04=$HOME/claude_stab/ckpt/pkg_m36b_ff04 qs_m36b=$HOME/claude_stab/ckpt/pkg_m36b_6997 11000-11029 34 > day1/qual_skills.log 2>&1
echo QUAL_EXIT > day1/qual.done
