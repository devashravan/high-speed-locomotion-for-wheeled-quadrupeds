#!/usr/bin/env bash
# Local: gait-only screen of d6a checkpoints 1610 and 1680 against the base, then print the table.
cd "D:/inter iit/collab/tools"
XT_D20_GAIT_ONLY=1 bash d20_screen.sh ${1:-d6a} ${2:-1610} ${3:-1680}
grep -a "runs \|^command\|^ \+[0-9]" d20_${1:-d6a}.txt | cut -c1-215
