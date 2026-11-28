#!/usr/bin/env bash
# Local: D step 1b (tracking under action delay, 1076 vs 919) on Mars, foreground over ssh (about 3 min), then fetch.
cd "D:/inter iit/collab/tools"
bash push_tools.sh d2_delay.py || exit 1
bash mars_cmd.sh 'cd claude_stab; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators already running: $n"; exit 1; }; C=$PWD/ckpt; XT_JOBS=16 ~/venvs/dhav/bin/python -W ignore tools/d2_delay.py speed/d2 b1d_1076=$C/pkg_b1d_1076_c70/model_jit.pt a1e_919=$C/pkg_a1e_919_c70/model_jit.pt > speed/d2_delay.txt 2>&1; cat speed/d2_delay.txt; df -h / | tail -1' > d2_delay.txt 2>&1
grep -c . d2_delay.txt; tail -2 d2_delay.txt
