#!/usr/bin/env bash
# Local (1 Dec): start launch run L1 on Mars's GPU in tmux claude_tr (tools/payload_l1.sh). Team lead's go: "Go, dip mean <= 4".
# Usage: mars_l1.sh smoke|go      (smoke = only the 13-update smoke, SMOKE_ONLY flag)
cd "D:/inter iit/collab/tools" || exit 1
MODE=${1:-}; case "$MODE" in smoke|go) ;; *) echo "Usage: $0 smoke|go"; exit 2;; esac
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"; M=mars@10.61.0.192
bash -n payload_l1.sh && bash -n d5_go_l1.sh && python -c "import ast; ast.parse(open('patch_objl1.py', encoding='utf-8').read())" || exit 1
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab || exit 9; pgrep -u $(id -un) -f "train[.]py" >/dev/null && { echo "L1_FAIL a training is running"; exit 3; }; tmux has-session -t =claude_tr 2>/dev/null && { echo "L1_FAIL tmux claude_tr exists"; exit 3; }; pgrep -f "tools/(payload_l1|slurm_payload)[.]sh" >/dev/null && { echo "L1_FAIL a payload is running"; exit 3; }; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m14/model_3289.pt || { echo "L1_FAIL m14 @3289 missing"; exit 3; }; F=$(df -Pm / | awk "NR==2 {print \$4}"); echo "disk free $F MB"; [ $F -ge 1200 ] || { echo "L1_FAIL disk"; exit 3; }; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; echo L1_CHECKS_OK' || { echo "Mars checks failed: nothing started"; exit 1; }
scp -q $K patch_objl1.py patch_objl1_alg.txt d5_go_l1.sh payload_l1.sh $M:claude_stab/tools/ || { echo "push failed"; exit 1; }
[ -f L1_ENV ] && { echo "--- L1_ENV:"; cat L1_ENV; scp -q $K L1_ENV $M:claude_stab/L1_ENV || exit 1; } || XT_HOST=mars bash mars_cmd.sh 'rm -f claude_stab/L1_ENV'
if [ "$MODE" = smoke ]; then XT_HOST=mars bash mars_cmd.sh 'touch claude_stab/SMOKE_ONLY'; else XT_HOST=mars bash mars_cmd.sh 'rm -f claude_stab/SMOKE_ONLY'; fi
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab && md5sum tools/patch_objl1.py tools/patch_objl1_alg.txt tools/payload_l1.sh tools/d5_go_l1.sh && tmux new-session -d -s claude_tr "bash tools/payload_l1.sh > payload_l1.log 2>&1" && sleep 15 && tmux ls | grep claude_tr | cut -c1-40 && tail -3 payload_l1.log | cut -c1-200'
md5sum patch_objl1.py patch_objl1_alg.txt payload_l1.sh d5_go_l1.sh
echo "MARS_L1_STARTED $MODE"
