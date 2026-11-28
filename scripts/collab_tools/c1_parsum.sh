#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh c1_go.sh c1_watch.sh patch_objc1.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; ~/venvs/dhav/bin/python tools/c1_sum.py b1d_1076; grep -h "terrain levels\|restored" b1d.log 2>/dev/null | tail -3' > c1_parent_sum.txt 2>&1
cat c1_parent_sum.txt
