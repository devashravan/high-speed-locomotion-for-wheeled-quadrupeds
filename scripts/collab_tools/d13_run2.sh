#!/usr/bin/env bash
# Local: which change brought the fall? Replay the same sprint -> reverse scenario for
#   d2e @1320 (strong tuck term, knee cost only while turning, reverse / slow practice 5 % + 5 %)
#   d2f @1300 and @1350 (earlier checkpoints of the run that falls at 1399; knee cost on all mid-speed running)
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d13_fall.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ "$n" -gt 0 ] && { echo "evaluators running: $n"; exit 1; }; C=$PWD/ckpt; L=$PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed; E=$(ls -d $L/*_d2e | tail -1); P=$C/pkg_$(basename $E)_1320_c70; mkdir -p $P; cp $E/model_1320_jit.pt $P/model_jit.pt && rm -rf $P/params && cp -r $C/pkg_b1d_1076_c70/params $P/ || exit 1; F=$C/pkg_2026-11-27_23-23-52_d2f; ~/venvs/dhav/bin/python -W ignore tools/d13_fall.py speed/d13 d2e_1320=$P/model_jit.pt d2f_1300=${F}_1300_c70/model_jit.pt d2f_1350=${F}_1350_c70/model_jit.pt' > d13_fall2.txt 2>&1
grep -c . d13_fall2.txt; grep "^====\|FAILED" d13_fall2.txt
