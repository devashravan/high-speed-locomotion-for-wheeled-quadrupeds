#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The 6.5 m/s model m2a @2590 with "calm whenever slow" + the LEG LATCH (pwrap
# gl=B0:B1): the sprint counts as "on" when all four thighs swing, because in m2a's sprint the wheels turn slower
# (mean 14-23 rad/s) than in the calm gait (29-36), which made the wheel-speed switch stick at 5.07 m/s.
# FLIPPED braking law. Does the sprint open to 6.50 again, and what happens with 30 ms delay (base: 12 of 12 contacts)?
#  1. 12-seed dashes 0 / 30 ms                                                          -> ps_cg.txt, cg_dash.txt
#       cg1 gl 2.5:4.5 | cg2 gl 3.5:5.5 | cg3 gl 4.5:6 | cg4 gl 3:5 without the shake rule | cg5 gl 3:5, cq 4:2.5
#       cg6 gl 3:5, cq 6:2.5 | cg7 gl 2:3.5 | cg8 gl 3:5, gentle margin 1.5        (all: ga 1:30:36:5, cq 5:2.5 unless said)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m2a_2590_c70; T=cg
sleep 20; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
A="ga=1.0:30:36:5"; C="cq=5:2.5,cqc=5"
V="${T}1@$A,gl=2.5:4.5,$C ${T}2@$A,gl=3.5:5.5,$C ${T}3@$A,gl=4.5:6.0,$C ${T}4@$A,gl=3.0:5.0 ${T}5@$A,gl=3.0:5.0,cq=4:2.5,cqc=5 ${T}6@$A,gl=3.0:5.0,cq=6:2.5,cqc=5 ${T}7@$A,gl=2.0:3.5,$C ${T}8@ga=1.5:30:36:5,gl=3.0:5.0,$C"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "batch not started"; exit 1; }
sleep 60
f=ps_$T
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
echo "=== $f"; python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135
echo CHAIN84_DONE > chain84_done.txt; echo CHAIN84_DONE
