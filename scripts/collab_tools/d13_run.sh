#!/usr/bin/env bash
# Local: replay the failing random-commands battery case (scenario seed 2, noise seeds 0-2) for 1076, d2b @1240 and
# d2f @1399 on Mars (9 evaluator runs, ~2 min) and fetch the analysis. Usage: d13_run.sh
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d13_fall.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n"; exit 1; }; C=$PWD/ckpt; ~/venvs/dhav/bin/python -W ignore tools/d13_fall.py speed/d13 b1d_1076=$C/pkg_b1d_1076_c70/model_jit.pt d2b_1240=$C/pkg_2026-11-27_21-42-19_d2b_1240_c70/model_jit.pt d2f_1399=$C/pkg_2026-11-27_23-23-52_d2f_1399_c70/model_jit.pt' > d13_fall.txt 2>&1
grep -c . d13_fall.txt; grep "^====" d13_fall.txt
