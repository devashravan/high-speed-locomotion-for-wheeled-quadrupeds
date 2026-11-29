#!/usr/bin/env bash
# Local chain (29 Nov, speed plan: TEACHER SEARCH round 3; NO training). Base p2 @2160.
# Round 2 (t2_dash.txt): first LEGAL teachers: i = rear fold 0.12 + ft -0.01 + fc -0.03: 6.101 / 6.220, gap 294.5 /
# 216.4, pitch -2.0, dip 3.4;  o = rear fold 0.12 + fc -0.04: 6.094 / 6.206, gap 291.7 / 215.4, pitch -1.7.
# There are 8-11 mm of gap margin and (for o) 0.3 deg of pitch margin: spend them on speed with a deeper rear fold
# (0.15 / 0.18) and a small rear-thigh shift.   12 paired seeds, 0 / 30 ms, plateau.   -> tools/ps_t3.txt, t3_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
G="kff=0,gate=5:6,wg=30:36"
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh t3 q@$G,kfr=0.15,fc=-0.04 r@$G,kfr=0.18,fc=-0.04 s@$G,kfr=0.15,fc=-0.05 t@$G,kfr=0.18,fc=-0.06 u@$G,kfr=0.12,fc=-0.04,rt=0.005 v@$G,kfr=0.15,fc=-0.05,rt=0.005 w@$G,kfr=0.12,fc=-0.02 x@$G,kfr=0.15,ft=-0.01,fc=-0.03\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_t3.txt" > ps_t3.txt 2>&1
python ps_table.py ps_t3.txt | tee t3_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_t3.txt | head -3
echo CHAIN19_DONE
