#!/usr/bin/env bash
# Local chain (29 Nov, speed plan THIGH TRACK, probe x2; NO training; the team lead: "train stage 3 and that thigh thing").
# Codex 181's rule (pwrap key x2): in the forward swing of a rear leg, where the knee makes > 10 W while the wheel is
# spinning up, shift up to 3 W from the knee to the thigh (thigh target - min(0.03, 3 / (40 |v|)) rad, knee target
# - min(0.15, 3 / P) * T / 40 rad). x2 = multiplier of both.  a / b / c on p2 @2160 alone, d / e on top of teacher b4.
# 12 paired seeds, 0 / 30 ms, plateau.   -> tools/ps_x2.txt, x2_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
G="kff=0,gate=5:6,wg=30:36"
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && df -Pm / | tail -1 | awk '{print \"mars free MB\", \$4}' && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh x2 a@x2=1 b@x2=2 c@x2=4 d@$G,kfr=0.12,fc=-0.025,x2=1 e@$G,kfr=0.12,fc=-0.025,x2=2 f@$G,kfr=0.12,fc=-0.025\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_x2.txt" > ps_x2.txt 2>&1
python ps_table.py ps_x2.txt | tee x2_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_x2.txt | head -3
echo CHAIN22_DONE
