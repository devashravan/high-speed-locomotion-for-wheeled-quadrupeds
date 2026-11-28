#!/usr/bin/env bash
# Apply the ObjA1 patch to the local own-fast tree and compile-check the three files.
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
R='D:\inter iit\own-fast\xterra_loco\mjlab'
"$PY" "D:/inter iit/collab/tools/patch_obja1.py" "$R"
"$PY" -m py_compile "D:/inter iit/own-fast/xterra_loco/mjlab/rl/relabel_bc.py" \
  "D:/inter iit/own-fast/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py" \
  "D:/inter iit/own-fast/xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py" && echo COMPILE_OK
tail -8 "D:/inter iit/own-fast/xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py"
