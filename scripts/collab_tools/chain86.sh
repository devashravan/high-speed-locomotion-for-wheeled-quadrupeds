#!/usr/bin/env bash
# Local chain (30 Nov, NO training): the gate of run m3 (s3d @2270 + "calm whenever slow", trained on ub, job 10552).
# First screen, FLIPPED law: @2450 6.216 / 6.054, obstacles 33 of 36, pushes 23 of 23, delayed contacts 4 of 12;
# @2380 6.196 / 6.063, obstacles 30 of 36, pushes 23 of 23, delayed contacts 0 of 12. Base s3d: 6.19 / 6.07, 22 of 54.
#  1. obstacle group, noise seeds 2 3 4 5, FLIPPED, for 2450 and 2380                      -> egj_m3g.txt
#  2. 36-seed dashes 0 / 30 ms, FLIPPED, for 2450 and 2380                                 -> ps_m3g_<ck>.txt
#  3. whole battery (93 / 114 cases), noise seeds 0 1 2, FLIPPED, for 2450; seed 0 for the base s3d -> egj_m3b.txt
#  4. whole battery, noise seed 0, PLATEAU law, for 2450                                   -> egj_m3p.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
A=pkg_m3_2450_c70; B=pkg_m3_2380_c70
sleep 5; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_* speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='2 3 4 5' bash tools/egj.sh m3g m3_2450=$A m3_2380=$B; XT_D1_NSEED=36 XT_PS_BASE=$A bash tools/psearch.sh m3g_2450 s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh m3g_2380 s@gate=5:6; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0 1 2' bash tools/egj.sh m3b m3_2450=$A; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m3bb s3d_2270=pkg_s3d_2270_c70; export XT_LEG_BRAKE=plateau; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m3p m3_2450=$A\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_m3g ps_m3g_2450 ps_m3g_2380 egj_m3b egj_m3bb egj_m3p; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tail -1; grep -a "^delay" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_\|fails" $f.txt | cut -c1-140;; esac
done
echo CHAIN86_DONE > chain86_done.txt; echo CHAIN86_DONE
