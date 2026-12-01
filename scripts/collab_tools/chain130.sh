#!/usr/bin/env bash
# Local chain (30 Nov ~17:45, NO training): the dash-time / acceleration / tracking teachers on m8 @2450, built on the
# laptop and uploaded as packages pkg_x_<name>: lb = launch boost, st = sprint stride 10 %, c9b = both, c9y = both +
# command correction (half gain from 3 m/s). Flipped law.
#  1. 36-seed dashes 0 / 30 ms, posture, the team lead's eval, each package unchanged          -> ps_gx.txt, gx_dash.txt
#  2. obstacle group, noise seeds 0-11, c9y                                            -> egj_gx.txt
#  3. push + delay groups, noise seeds 0 1 2, c9y                                      -> egj_gxd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 1; waitfree
mc "$BUSY"; [ $? -eq 1 ] || { echo "Mars still busy: batch not started"; exit 1; }
PS=""; for n in lb st c9b c9y; do PS="$PS XT_D1_NSEED=36 XT_PS_BASE=pkg_x_$n bash tools/gsearch.sh gx_$n $n@id;"; done
S12='0 1 2 3 4 5 6 7 8 9 10 11'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS XT_SEEDS='$S12' bash tools/egj.sh gx c9y=pkg_x_c9y; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gxd c9y=pkg_x_c9y\"" || { echo "batch not started"; exit 1; }
sleep 60
: > ps_gx.txt
for n in lb st c9b c9y; do
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gx_$n.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gx_$n.txt" > ps_gx_$n.txt 2>&1
  python ps_table.py ps_gx_$n.txt | tail -1 | tee -a gx_dash.txt; grep -a "^delay\|^cruise  0" ps_gx_$n.txt | sed 's/(per seed.*//' | cut -c1-170; echo "ps $n" >> chain130_stage.txt
done
for f in egj_gx egj_gxd; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12
  echo "$f" >> chain130_stage.txt
done
echo CHAIN130_DONE > chain130_done.txt; echo CHAIN130_DONE
