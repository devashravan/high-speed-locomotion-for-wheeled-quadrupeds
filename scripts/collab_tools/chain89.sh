#!/usr/bin/env bash
# Local chain (30 Nov, NO training): the battery of the PICK m3 @2380 (36-seed dashes, FLIPPED law: 6.199 / 6.060,
# delayed wheel contacts 2 of 36 against s3d's 11 of 36, wheel time at limit 33.2 %, dip 3.7; obstacles six seeds 85
# of 108 = 79 % against s3d's 41 %; pushes 23 of 23). chain86 had queued the battery for @2450 (6 of 36 delayed
# contacts, wheel 37 %), so it is replaced here.
#  1. whole battery (93 / 114 cases), noise seeds 0 1 2, FLIPPED law, m3 @2380                 -> egj_m3b.txt
#  2. whole battery, noise seed 0, FLIPPED law, base s3d @2270                               -> egj_m3bb.txt
#  3. whole battery, noise seed 0, PLATEAU law, m3 @2380                                     -> egj_m3p.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_* $HOME/claude_stab/speed/d1/ps_* $HOME/claude_stab/speed/hs_measured/ps_*; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0 1 2' bash tools/egj.sh m3b m3_2380=$B; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m3bb s3d_2270=pkg_s3d_2270_c70; export XT_LEG_BRAKE=plateau; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m3p m3_2380=$B\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_m3b egj_m3bb egj_m3p; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -14
done
echo CHAIN89_DONE > chain89_done.txt; echo CHAIN89_DONE
