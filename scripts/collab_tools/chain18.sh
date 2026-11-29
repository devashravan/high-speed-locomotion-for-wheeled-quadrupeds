#!/usr/bin/env bash
# Local chain (29 Nov, speed plan: TEACHER SEARCH round 2 around the rear knee fold; NO training). Base p2 @2160.
# Round 1 (t1_dash.txt): rear fold 0.12 = 6.174, gap 278.5 / 207.7, pitch -2.5. Front thigh forward 0.01 restores the
# gap (286.9 / 211.2) at 6.130 but pitch -2.6; pitch feedback fixes pitch (-1.3) but costs gap (267); rear thigh back
# adds speed (6.226) and more nose-up (-3.4). Round 2: front thigh forward + SHORTER FRONT LEGS (front calf more
# folded: the trim that removed nose-up in p1 and added speed), with and without a small rear thigh shift.
# 12 paired seeds, 0 / 30 ms, plateau braking.   -> tools/ps_t2.txt, t2_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
R="kff=0,kfr=0.12,gate=5:6,wg=30:36"
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh t2 i@$R,ft=-0.01,fc=-0.03 j@$R,ft=-0.01,fc=-0.06 k@$R,ft=-0.02,fc=-0.03 l@$R,ft=-0.02,fc=-0.06 m@$R,ft=-0.015,fc=-0.05,rt=0.01 n@$R,ft=-0.02,fc=-0.06,rt=0.01 o@$R,fc=-0.04 p@$R,ft=-0.01,kpf=1.5,dead=0.017,emax=0.03\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_t2.txt" > ps_t2.txt 2>&1
python ps_table.py ps_t2.txt | tee t2_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_t2.txt | head -3
echo CHAIN18_DONE
