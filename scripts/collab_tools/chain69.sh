#!/usr/bin/env bash
# Local chain (30 Nov, NO training): the lane bench again after chain68's dash batch died on a pwrap assert (hip 0.15).
# Geometry check (lane_geom.py, real collision model): +-0.075 still overlaps the wheels by ~7 mm, +-0.10 clears them
# by ~8 mm and moves the next contact (front rim on the rear calf) from 172 to ~125 mm axle distance. So test larger.
#  1. 12-seed dashes 0 / 30 ms, FLIPPED braking, base m2a @2590                         -> ps_lb.txt, lb_dash.txt
#       lbb base | lb10 -.10 / +.10 | lb12 -.125 / +.125 | lb15 -.15 / +.15 | lb18 -.18 / +.18 | lbr20 rear +.20 only
#       lb12k = lb12 + front knee lead cap .7 | lbrev = reverse +.10 / -.10 (control)
#  2. obstacle group x 3 noise seeds, FLIPPED braking, for lb12 lb15 lb18 lb12k               -> egj_lb.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
B=${XT_C69_BASE:-pkg_m2a_2590_c70}; T=${XT_C69_TAG:-lb}
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
G="gate=5:6"
V="${T}b@$G ${T}10@$G,fh=-0.10,rh=0.10 ${T}12@$G,fh=-0.125,rh=0.125 ${T}15@$G,fh=-0.15,rh=0.15 ${T}18@$G,fh=-0.18,rh=0.18 ${T}r20@$G,rh=0.20 ${T}12k@$G,fh=-0.125,rh=0.125,fkc=0.7 ${T}rev@$G,fh=0.10,rh=-0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "dash batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -a "^delay" ps_$T.txt | cut -c1-110
grep -a "PS_FAIL\|Traceback\|Error" ps_$T.txt | head -3
grep -qa "PS_DONE" ps_$T.txt || { echo "dash batch did not finish"; exit 1; }
waitfree
P="${T}12=pkg_ps_${T}12 ${T}15=pkg_ps_${T}15 ${T}18=pkg_ps_${T}18 ${T}12k=pkg_ps_${T}12k"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P\"" || { echo "obstacle batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$T.txt" > egj_$T.txt 2>&1
grep -a "measured \|EGJ_" egj_$T.txt | cut -c1-90
echo CHAIN69_DONE > chain69_done_$T.txt; echo CHAIN69_DONE
