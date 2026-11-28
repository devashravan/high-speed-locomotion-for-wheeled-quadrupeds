#!/usr/bin/env bash
# Local: read-only analysis of saved low-speed runs on Mars (no new evaluator runs).
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d6_lowspeed.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; ~/venvs/dhav/bin/python -W ignore tools/d6_lowspeed.py speed/d1 b1d_1076 a1e_919 d2a212222_1175; grep -n "wheel" rith/scripts/eval_scenario_dhav1w.py | grep -i "condim\|friction\|roll\|damp" | head -8; grep -rn "condim\|rolling" rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml | head -6; grep -rn "condim\|torsional\|rolling" xterra_loco/mjlab/assets/dhav1w/*.py xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml 2>/dev/null | head -8' > d6_lowspeed.txt 2>&1
cat d6_lowspeed.txt
