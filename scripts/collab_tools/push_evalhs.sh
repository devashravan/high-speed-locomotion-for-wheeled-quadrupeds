#!/usr/bin/env bash
# Local: syntax-check and push the evalhs copy of the team lead's eval (physics-rate duty columns added 28 Nov) to Mars.
cd "D:/inter iit/collab"
python -m py_compile evalhs/scripts/eval_policy_dhav1w.py evalhs/over95_table.py tools/ws_table.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes evalhs/scripts/eval_policy_dhav1w.py mars@10.61.0.192:claude_stab/evalhs/scripts/ || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes evalhs/over95_table.py mars@10.61.0.192:claude_stab/evalhs/ || exit 1
echo pushed
