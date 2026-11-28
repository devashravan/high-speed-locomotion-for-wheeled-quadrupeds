#!/usr/bin/env bash
# Local (28 Nov): posture wrapper search on e6 @2000 on Mars, no training (mars_psearch.sh + pwrap.py).
# Usage: psearch.sh <batch> <label>@<spec> [...]    -> tools/ps_<batch>.txt and the table (ps_table.py)
# Spec keys (pwrap.py): gate=lo:hi  fh ft fc rh rt rc (rad)  fw rw (rad/s)  wcap=f0:f1  kpf dead  ph pp ;  "id@" = e6.
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift; [ $# -ge 1 ] || { echo "no variants"; exit 1; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -m py_compile pwrap.py ps_table.py || { echo "SYNTAX ERROR"; exit 1; }
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
scp -q $K mars_psearch.sh mars@10.61.0.192:claude_stab/tools/psearch.sh || exit 1
bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_ps 2>/dev/null && { echo 'claude_ps already running'; exit 1; }; tmux new-session -d -s claude_ps \"XT_PS_BASE=${XT_PS_BASE:-pkg_e6_2000_c70} bash tools/psearch.sh $B $*\"" || exit 1
sleep 45
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_ps 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh "cat claude_stab/speed/ps_$B.txt" > ps_$B.txt 2>&1
grep -a "PS_FAIL\|Traceback\|Error" ps_$B.txt | head -5
python ps_table.py ps_$B.txt
tail -1 ps_$B.txt
