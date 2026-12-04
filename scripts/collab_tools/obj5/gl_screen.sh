#!/usr/bin/env bash
# Laptop (4 Dec): launch-gate teacher screen. Waits for the m14 baselines, then gl0 / gl10 / gl20 at W 34, 0 ms and gl0 at
# 20 ms, seeds 0-2, 2 evaluators at a time; then the launch table and the run metrics.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
source rt_run.sh
until [ -f rt_runs/m14/subon_w40_l0_s2/sub.npz ] && [ -f rt_runs/m14/subon_w34_l0_s2/sub.npz ]; do sleep 20; done
sleep 10
for s in 0 1 2; do run subon gl0 34 0 $s & run subon gl10 34 0 $s; wait; done
for s in 0 1 2; do run subon gl20 34 0 $s & run subon gl0 34 20 $s; wait; done
"$PY" launch.py 40 0 id m14
"$PY" launch.py 34 0 id m14 g1 m26 gl0 gl10 gl20
"$PY" launch.py 34 20 g1 m26 gl0
"$PY" gl_metrics.py
echo GL_SCREEN_DONE
