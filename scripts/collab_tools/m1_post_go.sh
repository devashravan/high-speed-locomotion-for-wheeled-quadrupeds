#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh posture_audit.py > /dev/null
bash mars_cmd.sh 'cd claude_stab; PY=$HOME/venvs/dhav/bin/python; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_c2a | tail -1); O=speed/c2/$(basename $R); echo "######## posture: held-out cases"; $PY -W ignore tools/posture_audit.py $O ref_1076 ref_1185 ref_FX7 c2a_1200 c2a_1264 2>&1; echo "######## posture: flat, 10 kg at the 9 PS COMs (1076 vs student)"; $PY -W ignore tools/posture_audit.py speed/m1pre 2>&1' > m1_posture.txt 2>&1
grep -c . m1_posture.txt; tail -1 m1_posture.txt
