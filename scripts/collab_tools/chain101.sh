#!/usr/bin/env bash
# Local chain (30 Nov ~07:45, NO training; run m5 is training on Mars's GPU meanwhile): obstacle group and push / delay
# groups for the LEGAL stride candidates of chain100 (36 seeds, flipped law; m3 6.199 / 18.02 s / 282.6 / 170.0 mm):
#   q1 = lead + stride 5 %                       6.411 / 17.63 s, 285.7 / 188.1 mm, 1 delayed contact of 36
#   q3 = lead + stride 10 % + front knee -0.01   6.448 / 17.55 s, 285.2 / 195.3 mm, 1 of 36, dip 3.9
#   q4 = lead + stride 15 % + front knee -0.015  6.480 / 17.48 s, 284.4 / 178.5 mm, 1 of 36, dip 4.0
# (lead alone p1: 6.369 / 17.72 s, obstacles 91 of 108; lead + stride 10 % p2: obstacles 84 with 4 falls.)
#  1. obstacle group, six noise seeds: q1 q3 q4     -> egj_qq.txt
#  2. push + delay groups, noise seeds 0 1 2: q3     -> egj_qqd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 3; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh qq q1=pkg_ps_q1 q3=pkg_ps_q3 q4=pkg_ps_q4; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh qqd q3=pkg_ps_q3\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_qq egj_qqd; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12
  echo "$f" >> chain101_stage.txt
done
echo CHAIN101_DONE > chain101_done.txt; echo CHAIN101_DONE
