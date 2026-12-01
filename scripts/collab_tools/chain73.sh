#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The fast line m2a is out: under the flipped law with 30 ms delay it touches wheels
# in 12 of 12 flat dashes, and every correction tried on its sprint (lanes, thigh guard, longer wheelbase) costs
# 0.75-2 m/s. The base for "stable at any cost" is the p2 family: s3d @2270 (6.19 / 6.07 flipped; flat 0 ms clean,
# 30 ms contact in 11 of 36, obstacles 22 of 54, pushes 23 of 23).
# Two teachers on s3d @2270, FLIPPED braking:
#   A. shake -> slower command (pwrap cq=L:C): trunk shake Q >= L rad/s makes the policy see command C
#   B. same-side guard for the delayed flat contact: calf lead cap (pgf) / thigh guard (pgtf, pgtr) from 0.27 m
#  1. 12-seed dashes 0 / 30 ms (speed cost on flat, contacts)                          -> ps_sq.txt, sq_dash.txt
#       sqb base | sq34 cq 3:4 | sq44 cq 4:4 | sq54 cq 5:4 | sq43 cq 4:3 | sq45 cq 4:4.5 | sqg1 pgf .5 | sqg3 thighs .5
#  2. obstacle group x noise seeds 0 1 2 for sq34 sq44 sq54 sq43 sq45                  -> egj_sq.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
sleep ${XT_C73_SLEEP:-60}; waitfree
B=${XT_C73_BASE:-pkg_s3d_2270_c70}; T=${XT_C73_TAG:-sq}
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
G="gate=5:6"; Q="pgd=0.27,pgw=0.05,pgt=0.05"
V="${T}b@$G ${T}34@cq=3:4 ${T}44@cq=4:4 ${T}54@cq=5:4 ${T}43@cq=4:3 ${T}45@cq=4:4.5 ${T}g1@$G,pgf=0.5 ${T}g3@$G,pgtf=0.5,pgtr=0.5,$Q"
P="${T}34=pkg_ps_${T}34 ${T}44=pkg_ps_${T}44 ${T}54=pkg_ps_${T}54 ${T}43=pkg_ps_${T}43 ${T}45=pkg_ps_${T}45"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "dash batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_$T.txt | head -3
grep -qa "PS_DONE" ps_$T.txt || { echo "dash batch did not finish"; exit 1; }
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P\"" || { echo "obstacle batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$T.txt" > egj_$T.txt 2>&1
grep -a "measured \|EGJ_" egj_$T.txt | cut -c1-80
echo CHAIN73_DONE > chain73_done_$T.txt; echo CHAIN73_DONE
