#!/usr/bin/env bash
# Local (28 Nov evening, speed plan step 1): physics-rate sprint audit on Mars. Makes a patched COPY of my evaluator
# (scripts/eval_scenario_dhav1w_sub.py; the original is not touched, so running batteries are unaffected), then runs
# tools/s3_sub.py with 3 evaluator processes. Usage: s3_sub.sh <batch> <label>=<package dir name> [...]
#   XT_S3_CMD=7     -> tools/s3_<batch>.txt
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no packages"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K patch_sub.py s3_sub.py mars@10.61.0.192:claude_stab/tools/ || exit 1
A=""; for V in "$@"; do A="$A ${V%%=*}=\$PWD/ckpt/${V#*=}/model_jit.pt"; done
bash mars_cmd.sh "cd claude_stab; for V in $*; do [ -f ckpt/\${V#*=}/model_jit.pt ] || { echo \"missing \$V\"; exit 1; }; done; cp rith/scripts/eval_scenario_dhav1w.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python tools/patch_sub.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python -m py_compile rith/scripts/eval_scenario_dhav1w_sub.py || exit 1; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] || { echo 'disk low'; exit 1; }; tmux has-session -t =claude_s3 2>/dev/null && { echo 'claude_s3 already running'; exit 1; }; rm -rf speed/s3_$B; tmux new-session -d -s claude_s3 \"XT_LEG_BRAKE=${XT_LEG_BRAKE:-plateau} XT_S3_CMD=${XT_S3_CMD:-7} ~/venvs/dhav/bin/python -W ignore tools/s3_sub.py speed/s3_$B $A > speed/s3_$B.txt 2>&1; tail -3 speed/s3_$B/*/*.log >> speed/s3_$B.txt 2>&1; rm -rf speed/s3_$B; echo S3_DONE >> speed/s3_$B.txt\"" || exit 1
sleep 20
for i in $(seq 1 80); do bash mars_cmd.sh 'tmux has-session -t =claude_s3 2>/dev/null' || break; sleep 10; done
bash mars_cmd.sh "cat claude_stab/speed/s3_$B.txt" > s3_$B.txt 2>&1
wc -l s3_$B.txt; grep -a "Traceback\|Error\|no runs\|S3_DONE" s3_$B.txt | head -5
