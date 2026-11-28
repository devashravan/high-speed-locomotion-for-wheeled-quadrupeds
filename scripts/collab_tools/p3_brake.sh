#!/usr/bin/env bash
# Local (28 Nov, Codex 171): braking of trained packages from commands 2 / 3 / 4 / 5 / 5.5 to 0 (brake_test.py, two
# noise seeds, 6 evaluator processes). Usage: p3_brake.sh <batch> <label>=<package dir name> [...] -> tools/brake_<batch>.txt
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no packages"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K brake_test.py mars@10.61.0.192:claude_stab/tools/ || exit 1
A=""; for V in "$@"; do A="$A ${V%%=*}=\$PWD/ckpt/${V#*=}/model_jit.pt"; done
bash mars_cmd.sh "cd claude_stab; for V in $*; do [ -f ckpt/\${V#*=}/model_jit.pt ] || { echo \"missing \$V\"; exit 1; }; done; tmux has-session -t =claude_bk 2>/dev/null && { echo 'claude_bk already running'; exit 1; }; tmux new-session -d -s claude_bk \"while pgrep -f 'eval_(scenario|policy)_dhav1w[.]py' > /dev/null; do sleep 10; done; [ \\\$(df -Pm / | awk 'NR==2 {print \\\$4}') -ge 600 ] || { echo BK_FAIL disk low > speed/brake_$B.txt; exit 1; }; rm -rf speed/bk_$B; ~/venvs/dhav/bin/python -W ignore tools/brake_test.py speed/bk_$B $A > speed/brake_$B.txt 2>&1; rm -rf speed/bk_$B; echo BK_DONE >> speed/brake_$B.txt\"" || exit 1
sleep 30
for i in $(seq 1 160); do bash mars_cmd.sh 'tmux has-session -t =claude_bk 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/brake_$B.txt" > brake_$B.txt 2>&1
cut -c1-200 brake_$B.txt
