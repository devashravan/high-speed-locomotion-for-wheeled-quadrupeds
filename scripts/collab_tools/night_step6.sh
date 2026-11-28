#!/usr/bin/env bash
# Local: screen e4's checkpoints beside the running battery (5 dash workers, evaluator total kept <= 17).
cd "D:/inter iit/collab/tools"
LAST=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_e4/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tail -1' | tr -d '\r')
XT_NOWAIT=1 XT_JOBS=5 bash e_screen.sh e4 1750 $LAST > night_es_e4.txt 2>&1; cat night_es_e4.txt
