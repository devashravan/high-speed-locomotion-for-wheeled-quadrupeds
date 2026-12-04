#!/usr/bin/env bash
# Laptop (4 Dec): team lead's model_5500 (pk/x5500, mirror-averaged export like ours) vs m26 @6000 (pk/m26_6000).
# Dash at W 34 / 30 / 28 / 26 (seeds 0-2): stride at low wheel limits + launch (t20m); steady commands 2 / 3 at W 33 / 28
# (seeds 0-1): low-speed tracking at high damping (team lead: "poor low speed tracking at high dampings").
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
export Z5_JOBS=2
Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "x5500d=D:/inter iit/collab/obj5/pk/x5500" "m26kd=D:/inter iit/collab/obj5/pk/m26_6000" 0-2 34,30,28,26
Z5_CELLS=cmd2,cmd3 "$PY" -W ignore zero5.py run "x5500c=D:/inter iit/collab/obj5/pk/x5500" "m26kc=D:/inter iit/collab/obj5/pk/m26_6000" 0-1 33,28
"$PY" zero5.py report x5500d m26kd x5500c m26kc | grep -v "nan  *nan  *|  *nan"
echo X5500_DONE
