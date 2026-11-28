#!/usr/bin/env bash
# Local: hard-stop test on Mars for 1076, d2f @1399 and named d2g checkpoints (48 runs per policy, ~10 s each).
# Usage: d15_run.sh <d2g ckpt> [...]
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d15_stop.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; [ \"\$(df -Pm / | awk 'NR==2 {print \$4}')\" -ge 600 ] || { echo 'disk low'; exit 1; }; while pgrep -f 'eval_scenario_dhav1w[.]py' > /dev/null; do sleep 10; done; C=\$PWD/ckpt; R=\$(basename \$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2g | tail -1)); A=\"b1d_1076=\$C/pkg_b1d_1076_c70/model_jit.pt d2f_1399=\$C/pkg_2026-11-27_23-23-52_d2f_1399_c70/model_jit.pt\"; for M in $*; do A=\"\$A d2g_\$M=\$C/pkg_\${R}_\${M}_c70/model_jit.pt\"; done; PYTHONPATH=\$PWD XT_JOBS=16 ~/venvs/dhav/bin/python -W ignore tools/d15_stop.py speed/d15 \$A; find speed/d15 -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'" > d15_stop.txt 2>&1
cat d15_stop.txt
