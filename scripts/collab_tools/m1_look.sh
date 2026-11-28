#!/usr/bin/env bash
# Read-only: how the battery builds B/random_cmds and the exact arguments of its scenario seed 2.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; D=speed/deva_sweep/d2f_1399_c70_nz0_measured; head -2 $D/cases.tsv | cut -c1-300; grep -i "random_cmds" $D/cases.tsv | cut -c1-700; echo "--- script"; grep -n -i "random_cmds\|random-cmd\|cmd-random" rith/scripts/eval_scenario_dhav1w.sh | cut -c1-260 | head -12; echo "--- evaluator args"; grep -n "random" rith/scripts/eval_scenario_dhav1w.py | cut -c1-220 | head -30; ls $D/B | head -20' > m1_look.txt 2>&1
cat m1_look.txt
