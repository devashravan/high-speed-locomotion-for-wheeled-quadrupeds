#!/usr/bin/env bash
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" "D:/inter iit/collab/tools/patch_obja1c.py" 'D:\inter iit\own-fast\xterra_loco\mjlab'
"$PY" -m py_compile "D:/inter iit/own-fast/xterra_loco/mjlab/rl/relabel_bc.py" && echo COMPILE_OK
