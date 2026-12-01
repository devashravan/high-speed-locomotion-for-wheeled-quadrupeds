#!/usr/bin/env bash
# Local chain (30 Nov, NO training), base s3d @2270, FLIPPED braking law. New facts: command limit 3.0 passes EVERY
# obstacle run (36 of 36; 2.5: 35; 3.5: 17 of 18; 4.5: 16 of 18), pushes stay 23 of 23 with the teachers, and the
# remaining failures of the teacher cs8 (31 of 36) are grazes at the calm -> sprint hand-over on rough ground (mixed
# course: 4.8 m/s at the end of an uneven segment, then a bar). So: the calm gait may only SPEED UP over quiet ground
# (pwrap gq=QLO:QHI:CF:DD), settling near command CF on rough ground. Also fixed: the gentle rule is now gated on the
# GIVEN command (a partial shake used to switch it off).
#  1. 12-seed dashes 0 / 30 ms                                                           -> ps_cd.txt, cd_dash.txt
#       cd1 ga 1:32:37, gq 1.2:2.2:2.8:.3, cq 5:2.8, cql 2.0 | cd2 gq 1.5:2.6, cql 2.4 | cd3 = cd1 with CF / C 2.5
#       cd4 = cd3 with window 30:36 | cd5 = cd1 with CF / C 3.0 | cd6 = cd1 without cql | cd7 = cs8 (reference, fixed)
#       cd8 = cd1 with gq 1.0:1.8, cql 1.8
#  2. obstacle group x noise seeds 0 1 for all eight                                       -> egj_cd.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_s3d_2270_c70; T=cd
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_c8* $HOME/claude_stab/speed/deva_sweep/egj_cs* $HOME/claude_stab/speed/d1/ps_*; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
A="ga=1.0:32:37:5"; C="cqc=5"
V="${T}1@$A,gq=1.2:2.2:2.8:0.3,cq=5:2.8,cql=2.0,$C ${T}2@$A,gq=1.5:2.6:2.8:0.3,cq=5:2.8,cql=2.4,$C ${T}3@$A,gq=1.2:2.2:2.5:0.3,cq=5:2.5,cql=2.0,$C ${T}4@ga=1.0:30:36:5,gq=1.2:2.2:2.5:0.3,cq=5:2.5,cql=2.0,$C ${T}5@$A,gq=1.2:2.2:3.0:0.3,cq=5:3.0,cql=2.0,$C ${T}6@$A,gq=1.2:2.2:2.8:0.3,cq=5:2.8,$C ${T}7@ga=1.0:30:36:5,cq=5:2.5,$C ${T}8@$A,gq=1.0:1.8:2.8:0.3,cq=5:2.8,cql=1.8,$C"
P=""; for n in 1 2 3 4 5 6 7 8; do P="$P ${T}$n=pkg_ps_${T}$n"; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1' bash tools/egj.sh $T $P\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_$T egj_$T; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-118;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN80_DONE > chain80_done.txt; echo CHAIN80_DONE
