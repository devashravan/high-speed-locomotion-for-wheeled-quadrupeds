#!/usr/bin/env bash
# Local (28 Nov): mid / low speed posture wrapper search on p1 @2080, no training (mars_msearch.sh + pwrap.py).
# Usage: msearch.sh <batch> <label>@<spec> [...]   ("id@" = p1 @2080)  -> tools/ms_<batch>.txt, compact table printed
# Spec keys as in psearch.sh plus gout=lo:hi (fade out with the command).
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no variants"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile pwrap.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q $K pwrap.py p1_one.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
scp -q $K mars_msearch.sh mars@10.61.0.192:claude_stab/tools/msearch.sh || exit 1
bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_ms 2>/dev/null && { echo 'claude_ms already running'; exit 1; }; tmux new-session -d -s claude_ms \"XT_MS_BASE=${XT_MS_BASE:-pkg_p1_2080_c70} XT_MS_CMDS='${XT_MS_CMDS:-2 3 3.5 4 4.5 5}' bash tools/msearch.sh $B $*\"" || exit 1
sleep 45
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_ms 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/ms_$B.txt" > ms_$B.txt 2>&1
grep -a "MS_FAIL\|Traceback\|runs with" ms_$B.txt | head -4
grep -a "^T__c" ms_$B.txt | cut -c1-152
tail -1 ms_$B.txt
