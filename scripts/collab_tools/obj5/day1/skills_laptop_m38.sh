#!/usr/bin/env bash
# Laptop CPU: skills block of the final qualification (zero5, W34, fresh seeds 11000-11029) for m38 @7296.
cd "/d/inter iit/collab/obj5" || exit 1
export Z5_PY="D:\\inter iit\\high-speed-locomotion-for-wheeled-quadrupeds\\.venv\\Scripts\\python.exe"
export Z5_EV="D:\\inter iit\\collab\\obj5\\rith_slope_local"
export Z5_JOBS=8 PYTHONUTF8=1
"$Z5_PY" -W ignore zero5.py run qsL_m38="D:\\inter iit\\collab\\obj5\\pk\\m38_7296" 11000-11029 34 > day1/skills_laptop_m38.log 2>&1
echo SKILLS_LAPTOP_EXIT >> day1/skills_laptop_m38.log
