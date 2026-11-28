#!/usr/bin/env bash
# Local (28 Nov): obstacle group (18 runs x noise seeds 0 / 1) for posture-wrapper variants of e6 (mars_egrp.sh).
# Usage: egrp.sh <batch> <label>@<spec> [...]   ("id@" = e6)   -> tools/eg_<batch>.txt
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no variants"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile pwrap.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
scp -q $K mars_egrp.sh mars@10.61.0.192:claude_stab/tools/egrp.sh || exit 1
bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_eg 2>/dev/null && { echo 'claude_eg already running'; exit 1; }; tmux new-session -d -s claude_eg \"XT_SEEDS='${XT_SEEDS:-0 1}' bash tools/egrp.sh $B $*\"" || exit 1
sleep 45
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_eg 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/eg_$B.txt" > eg_$B.txt 2>&1
grep -a "measured\|fails\|EG_" eg_$B.txt
