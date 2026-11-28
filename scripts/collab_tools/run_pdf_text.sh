#!/usr/bin/env bash
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
"$PY" "D:/inter iit/collab/tools/pdf_text.py" "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/xTerra Robotics.pdf" "D:/inter iit/collab/ps_xterra_text.txt" \
  || { "$PY" -m pip install pypdf -q && "$PY" "D:/inter iit/collab/tools/pdf_text.py" "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/xTerra Robotics.pdf" "D:/inter iit/collab/ps_xterra_text.txt"; }
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds" && git show 7f3f6fb:README.md > "D:/inter iit/collab/xterra_readme_original.md" && wc -l "D:/inter iit/collab/xterra_readme_original.md"
