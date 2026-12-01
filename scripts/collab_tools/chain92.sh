#!/usr/bin/env bash
# Local chain (30 Nov, NO training): the gate of m4 @2700 (the 6.5 m/s line with the calm start; trained on Mars).
# First screen, FLIPPED law: 6.471 / 6.141, obstacles 34 of 36, pushes 19 of 23, delayed wheel contacts 12 of 12.
#  1. obstacle group, noise seeds 2 3 4 5, FLIPPED                                       -> egj_m4g.txt
#  2. 36-seed dashes 0 / 30 ms, FLIPPED                                                  -> ps_m4g.txt
#  3. whole battery (93 / 114 cases), noise seeds 0 1 2, FLIPPED                          -> egj_m4b.txt
#  4. whole battery, noise seed 0, PLATEAU law                                           -> egj_m4p.txt
#  5. whole battery, noise seed 0, FLIPPED, for the 6.5 model before the fix (m2a @2590)  -> egj_m4bb.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
A=pkg_m4_${1:-2700}_c70
sleep 5; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_* speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='2 3 4 5' bash tools/egj.sh m4g m4=$A; XT_D1_NSEED=36 XT_PS_BASE=$A bash tools/psearch.sh m4g s@gate=5:6; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0 1 2' bash tools/egj.sh m4b m4=$A; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m4bb m2a_2590=pkg_m2a_2590_c70; export XT_LEG_BRAKE=plateau; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m4p m4=$A\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_m4g ps_m4g egj_m4b egj_m4bb egj_m4p; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tail -1; grep -a "^delay" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
done
echo CHAIN92_DONE > chain92_done.txt; echo CHAIN92_DONE
