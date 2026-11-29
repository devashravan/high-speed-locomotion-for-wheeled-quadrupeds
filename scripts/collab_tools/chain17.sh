#!/usr/bin/env bash
# Local chain (29 Nov, speed plan: TEACHER SEARCH around the rear knee fold; NO training). Base p2 @2160. The rear
# fold 0.12 rad gives 6.174 / 6.266 but dash wheel distance 278.5 / 207.7 (floors 283.6 / 212.4) and pitch -2.5
# (limit 2). Trims that made p1 / p2, added on the sprint only (gate 5 -> 6, wheels spun up 30 -> 36 rad/s):
#   rt = rear thigh offset (+ = leg swept back, axle ~4.7 mm per 0.01 rad), ft = front thigh (- = forward),
#   kpf = pitch feedback on leg length (nose up -> rear legs longer), kff = front knee fold (widened spacing alone)
# 12 paired seeds, 0 / 30 ms, plateau braking.   -> tools/ps_t1.txt, t1_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
R="kff=0,kfr=0.12,gate=5:6,wg=30:36"
PF="kpf=3,dead=0.017,emax=0.03"
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh t1 r12@$R a@$R,rt=0.01 b@$R,rt=0.02 c@$R,$PF d@$R,rt=0.01,$PF e@$R,rt=0.02,$PF f@$R,ft=-0.01 g@kff=0.12,kfr=0.12,gate=5:6,wg=30:36,rt=0.01 h@kff=0,kfr=0.09,gate=5:6,wg=30:36,rt=0.01,$PF\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_t1.txt" > ps_t1.txt 2>&1
python ps_table.py ps_t1.txt | tee t1_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_t1.txt | head -3
echo CHAIN17_DONE
