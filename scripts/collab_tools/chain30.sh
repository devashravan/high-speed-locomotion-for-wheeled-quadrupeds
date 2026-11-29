#!/usr/bin/env bash
# Local chain (29 Nov, NO training; the team lead: "can we fix the 2.5 degree nose up ... and then use that 6.17 teacher").
# Base R = rear knee fold alone on p2 @2160 (kff=0,kfr=0.12,gate=5:6,wg=30:36): 6.174 / 6.266, obstacles 52 of 54,
# but pitch -2.5 and dash wheel distance 278.5 (p2 283.2). The front-leg shortening that fixed pitch before (fc) costs
# speed and obstacle cases. Other ways to bring the nose down, each alone on R, 12 paired seeds, 0 / 30 ms, plateau:
#   a / b  rear knee a little straighter in general (rc +0.02 / +0.04): raises the rear
#   c / d  rear leg longer along its own line (rc +0.03, rt -0.015 / rc +0.05, rt -0.025): wheel stays under the hip
#   e / f  the policy's own pitch command (pp +0.1 / -0.1)
#   g      pitch feedback only above 2 deg nose-up, small cap (kpf 3, dead 0.035, emax 0.015)
#   h      half of b4's front shortening (fc -0.0125)
#   -> tools/ps_p5.txt, p5_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"
scp -q $K mars_psearch.sh mars@10.61.0.192:claude_stab/tools/psearch.sh || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
V="a@$R,rc=0.02 b@$R,rc=0.04 c@$R,rc=0.03,rt=-0.015 d@$R,rc=0.05,rt=-0.025 e@$R,pp=0.1 f@$R,pp=-0.1 g@$R,kpf=3,dead=0.035,emax=0.015 h@$R,fc=-0.0125"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && df -Pm / | awk 'NR==2 {print \"mars free MB\", \$4}' && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh p5 $V\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p5.txt" > ps_p5.txt 2>&1
python ps_table.py ps_p5.txt | tee p5_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_p5.txt | head -3
echo CHAIN30_DONE
