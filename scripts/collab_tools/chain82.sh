#!/usr/bin/env bash
# Local chain (30 Nov, NO training on Mars; the copy run m3 is training on ub, job 10552, teacher = cd7 below).
# Base s3d @2270, FLIPPED braking law. The teacher as trained (pwrap fixed: gentle rule gated on the GIVEN command)
# and the "speed up only over quiet ground" versions:
#   cd7 ga 1:30:36:5, cq 5:2.5 (the teacher of m3)
#   cd1 ga 1:32:37:5, gq 1.2:2.2:2.8:.3, cq 5:2.8, cql 2.0 | cd3 = cd1 with CF / C 2.5 | cd4 = cd3, window 30:36
#  1. 12-seed dashes 0 / 30 ms                                                 -> ps_cd.txt, cd_dash.txt
#  2. obstacle group x noise seeds 0 1 2                                       -> egj_cd.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_s3d_2270_c70; T=cd
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
A="ga=1.0:32:37:5"; C="cqc=5"
V="${T}7@ga=1.0:30:36:5,cq=5:2.5,$C ${T}1@$A,gq=1.2:2.2:2.8:0.3,cq=5:2.8,cql=2.0,$C ${T}3@$A,gq=1.2:2.2:2.5:0.3,cq=5:2.5,cql=2.0,$C ${T}4@ga=1.0:30:36:5,gq=1.2:2.2:2.5:0.3,cq=5:2.5,cql=2.0,$C"
P=""; for n in 7 1 3 4; do P="$P ${T}$n=pkg_ps_${T}$n"; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_$T egj_$T; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN82_DONE > chain82_done.txt; echo CHAIN82_DONE
