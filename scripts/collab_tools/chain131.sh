#!/usr/bin/env bash
# Local chain (30 Nov ~18:00, NO training): which rule of the combined teacher c9y hurts the obstacle courses?
# c9y = 60 of 96 against m8 @2450's 74 of 96 (self-contacts 33 vs 18). Obstacle group, noise seeds 0-5, for
# lb (launch boost only) and st (sprint stride only), flipped law.                       -> egj_gy.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 1; waitfree
mc "$BUSY"; [ $? -eq 1 ] || { echo "Mars still busy: batch not started"; exit 1; }
S6='0 1 2 3 4 5'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S6' bash tools/egj.sh gy lb=pkg_x_lb st=pkg_x_st\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_gy; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140
done
echo CHAIN131_DONE > chain131_done.txt; echo CHAIN131_DONE
