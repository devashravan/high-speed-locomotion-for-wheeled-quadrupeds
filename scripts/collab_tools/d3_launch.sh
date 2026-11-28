#!/usr/bin/env bash
# Local: D step 1c (full speed sweep -1 ... 7 at 0 / 20 ms, hard turns, turn posture) on Mars, foreground over ssh.
cd "D:/inter iit/collab/tools"
bash push_tools.sh d3_sweep.py || exit 1
bash mars_cmd.sh 'cd claude_stab; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators already running: $n"; exit 1; }; C=$PWD/ckpt; XT_JOBS=16 ~/venvs/dhav/bin/python -W ignore tools/d3_sweep.py speed/d1 b1d_1076=$C/pkg_b1d_1076_c70/model_jit.pt a1e_919=$C/pkg_a1e_919_c70/model_jit.pt > speed/d3_sweep.txt 2>&1; cat speed/d3_sweep.txt; df -h / | tail -1' > d3_sweep.txt 2>&1
grep -c . d3_sweep.txt; tail -2 d3_sweep.txt
