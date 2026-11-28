#!/usr/bin/env bash
# Local: contact-force gait measurement on Mars for the base d2g @1528 and b1d_1076 (84 short runs, ~3 min).
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d17_gait.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n"; exit 1; }; C=$PWD/ckpt; PYTHONPATH=$PWD XT_JOBS=16 ~/venvs/dhav/bin/python -W ignore tools/d17_gait.py speed/d17 d2g_1528=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt b1d_1076=$C/pkg_b1d_1076_c70/model_jit.pt; find speed/d17 -name timeseries.npz -delete; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"' > d17_gait.txt 2>&1
cat d17_gait.txt
