#!/usr/bin/env bash
# Local chain beside the fresh-seed batteries (5 workers each, evaluator total kept <= 17): screen e8 (dash + duty),
# sprint-turn check for e8 / e6 against the base, then screen e7.
cd "D:/inter iit/collab/tools"
sleep 60
L8=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e8/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_NOWAIT=1 XT_JOBS=5 bash e_screen.sh e8 2050 $L8 > night_es_e8.txt 2>&1; cat night_es_e8.txt
bash e_yaw.sh e8 e6_2000=pkg_e6_2000_c70 e8_2050=pkg_e8_2050_c70 e8_$L8=pkg_e8_${L8}_c70
L7=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e7/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_NOWAIT=1 XT_JOBS=5 bash e_screen.sh e7 $L7 > night_es_e7.txt 2>&1; cat night_es_e7.txt
echo "STEP11_DONE e8 $L8 e7 $L7"
