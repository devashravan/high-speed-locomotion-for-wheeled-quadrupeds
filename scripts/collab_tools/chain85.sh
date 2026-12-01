#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The 6.5 m/s model m2a @2590, FLIPPED law. With the leg latch the sprint opens
# again (cg1: 6.490 / 6.084, obstacles 30 of 36 against 20 of 54), but two weaknesses of the sprint itself stay:
# 30 ms delay = wheel contact in 12 of 12 dashes (10 and 20 ms are clean), top-speed pushes 17 of 23.
# New rule "moderate shake -> hand-over gait" (pwrap cm=Q0:Q1:C): clean sprint Q <= 2.9 (3.9 at 10 ms); 30 ms delay
# p90 4.7. In the half-way gait at command ~5.3 the delayed contacts were 1 of 12.
#  1. 12-seed dashes 0 / 30 ms                                                          -> ps_ch.txt, ch_dash.txt
#       all: ga 1:30:36:5, gl 2.5:4.5.  ch1 cm 3:4.5:5.3, cq 6:2.5 | ch2 cm 3.2:5:5.3, cq 6.5 | ch3 cm 3:4.5:5.5
#       ch4 cm 3.5:5.5:5.0, cq 7 | ch5 cm 3:4.5:5.0 | ch6 cm 4:5.5:5.3, cq 7 | ch7 cm 3:4:5.3 | ch8 cm 3:4.5:5.3 alone
#  With XT_C85_STAGE=2 <labels>: push group (seed 0) and obstacle group (seeds 0 1) for the given labels
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m2a_2590_c70; T=ch
sleep 5; waitfree
if [ "${XT_C85_STAGE:-1}" = 2 ]; then
  shift 0; P=""; for L in "$@"; do P="$P $L=pkg_ps_$L"; done
  mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh ${T}d $P; XT_SEEDS='0 1' bash tools/egj.sh ${T} $P\"" || { echo "batch not started"; exit 1; }
  sleep 60
  for f in egj_${T}d egj_$T; do
    for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
    mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
    echo "=== $f"; grep -a "measured \|EGJ_\|FAIL" $f.txt | cut -c1-90
  done
  echo CHAIN85_STAGE2_DONE; exit 0
fi
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
A="ga=1.0:30:36:5,gl=2.5:4.5"; C="cqc=5"
V="${T}1@$A,cm=3.0:4.5:5.3,cq=6:2.5,$C ${T}2@$A,cm=3.2:5.0:5.3,cq=6.5:2.5,$C ${T}3@$A,cm=3.0:4.5:5.5,cq=6:2.5,$C ${T}4@$A,cm=3.5:5.5:5.0,cq=7:2.5,$C ${T}5@$A,cm=3.0:4.5:5.0,cq=6:2.5,$C ${T}6@$A,cm=4.0:5.5:5.3,cq=7:2.5,$C ${T}7@$A,cm=3.0:4.0:5.3,cq=6:2.5,$C ${T}8@$A,cm=3.0:4.5:5.3,$C"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_c*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "batch not started"; exit 1; }
sleep 60
f=ps_$T
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
echo "=== $f"; python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135
echo CHAIN85_DONE > chain85_done.txt; echo CHAIN85_DONE
