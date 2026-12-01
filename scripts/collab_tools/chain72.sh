#!/usr/bin/env bash
# Local chain (30 Nov, NO training). Lanes are dead (lb_dash.txt: +-0.10 rad puts the wheels in different lanes, tracks
# 273 / 442, but the front leg then runs on into the rear calf at ~119 mm, still 12 of 12 delayed contacts, and the
# offset costs 0.75 m/s). The over-travel itself has to be stopped, and the knee cannot do it under the flipped law.
# NEW: the predictive same-side guard acting on the THIGHS (pwrap pgtf / pgtr): thigh motors sweep at <= 7 rad/s where
# the flipped curve still gives 38.7 N m. Plus Codex 192's longer wheelbase (constant ft / rt).
#  1. 12-seed dashes at 0 / 30 ms, FLIPPED braking, base m2a @2590                    -> ps_tg.txt, tg_dash.txt
#       tgb base | tg1 both thighs .3 from 0.34 m | tg2 front .5 | tg3 rear .5 | tg4 both .5 from 0.40 m
#       tg5 both .3 + front calf lead cap .5 from 0.40 m | wb8 wheelbase -.08 / +.08 | wb12 -.12 / +.12
#  2. then the command-limit bench of s3d @2270 (chain71.sh)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
B=${XT_C72_BASE:-pkg_m2a_2590_c70}; T=${XT_C72_TAG:-tg}
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
G="gate=5:6"; Q="pgd=0.34,pgw=0.08,pgt=0.06"; Q2="pgd=0.40,pgw=0.10,pgt=0.06"
V="${T}b@$G ${T}1@$G,pgtf=0.3,pgtr=0.3,$Q ${T}2@$G,pgtf=0.5,$Q ${T}3@$G,pgtr=0.5,$Q ${T}4@$G,pgtf=0.5,pgtr=0.5,$Q2 ${T}5@$G,pgtf=0.3,pgtr=0.3,pgf=0.5,pgk=0.05,$Q2 ${T}w8@$G,ft=-0.08,rt=0.08 ${T}w12@$G,ft=-0.12,rt=0.12"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/s4_o; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "dash batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_$T.txt | head -3
echo CHAIN72_DASH_DONE > chain72_done_$T.txt
[ "${XT_C72_CAP:-1}" = 1 ] && bash chain71.sh 2>&1 | tail -30
echo CHAIN72_DONE
