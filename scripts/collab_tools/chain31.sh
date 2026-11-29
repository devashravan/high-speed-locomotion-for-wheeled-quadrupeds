#!/usr/bin/env bash
# Local chain (29 Nov, NO training; nose-down teacher, round 2). Round 1 (p5_dash.txt) on R = rear fold alone
# (6.174 / 6.266, pitch -2.5, distance 278.5 / 207.7): rear knee straighter rc +0.02 -> 6.188 / 6.202, pitch -2.0,
# distance 273.8 / 205.7;  rc +0.04 -> 6.204 / 6.150, pitch -1.6, 269.9 / 202.9;  capped pitch feedback -> 6.161,
# -1.9, 271.7;  fc -0.0125 -> 6.154 / 6.241, -2.3, 283.9 / 212.5;  ft -0.01 (earlier) -> distance +8 mm.
# p2 on 36 seeds: distance 283.2 / 197.5. Round 2 = win the 0 ms distance back on top of rc:
#   a rc .02 + ft -.01      b rc .04 + ft -.01      c rc .04 + ft -.02       d rc .02 + pp +.1
#   e rc .04 + fc -.0125    f rc .02 + fc -.0125    g rc .03                 h rc .03 + fc -.0125 + ft -.005
#   -> tools/ps_p6.txt, p6_dash.txt
# then the obstacle group x 3 seeds for round 1's two best (rc .02, rc .04)   -> tools/egj_p5.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"
V="a@$R,rc=0.02,ft=-0.01 b@$R,rc=0.04,ft=-0.01 c@$R,rc=0.04,ft=-0.02 d@$R,rc=0.02,pp=0.1 e@$R,rc=0.04,fc=-0.0125 f@$R,rc=0.02,fc=-0.0125 g@$R,rc=0.03 h@$R,rc=0.03,fc=-0.0125,ft=-0.005"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && df -Pm / | awk 'NR==2 {print \"mars free MB\", \$4}' && bash tools/mkt.sh trc2 pkg_p2_2160_c70 '$R,rc=0.02' | tail -1 && bash tools/mkt.sh trc4 pkg_p2_2160_c70 '$R,rc=0.04' | tail -1 && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh p6 $V; XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh p5 rc2=pkg_ps_trc2 rc4=pkg_ps_trc4\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p6.txt" > ps_p6.txt 2>&1
python ps_table.py ps_p6.txt | tee p6_dash.txt
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_p5.txt" > egj_p5.txt 2>&1
grep -a "measured\|FAIL" egj_p5.txt | cut -c1-120
echo CHAIN31_DONE
