#!/usr/bin/env bash
# Local chain (30 Nov ~18:30, NO training): teachers built against xTerra's list, uploaded as packages pkg_x_<name>:
# b1 = s3d + shake-calm + lead + sprint stride + launch boost + hip rule with yaw gate (no speed-calm),
# a1 = m5 + sprint stride + launch boost + hip rule with yaw gate (speed-calm kept). Flipped law.
#  1. 36-seed dashes 0 / 30 ms, posture, the team lead's eval                                  -> ps_gw_<n>.txt, gw_dash.txt
#  2. obstacle group, noise seeds 0-5, both                                            -> egj_gw.txt
#  3. push + delay groups, noise seeds 0 1 2, b1                                       -> egj_gwd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 1; waitfree
mc "$BUSY"; [ $? -eq 1 ] || { echo "Mars still busy: batch not started"; exit 1; }
PS=""; for n in t2 t0; do PS="$PS XT_D1_NSEED=36 XT_PS_BASE=pkg_x_$n bash tools/gsearch.sh gw_$n $n@id;"; done
S6='0 1 2 3 4 5'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS XT_SEEDS='$S6' bash tools/egj.sh gw t2=pkg_x_t2 t0=pkg_x_t0; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gwd t2=pkg_x_t2 t0=pkg_x_t0\"" || { echo "batch not started"; exit 1; }
sleep 60
: > gw_dash.txt
for n in t2 t0; do
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gw_$n.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gw_$n.txt" > ps_gw_$n.txt 2>&1
  python ps_table.py ps_gw_$n.txt | tail -1 | tee -a gw_dash.txt; grep -a "^delay\|^cruise  0" ps_gw_$n.txt | sed 's/(per seed.*//' | cut -c1-170; echo "ps $n" >> chain133_stage.txt
done
for f in egj_gw egj_gwd; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140
  echo "$f" >> chain133_stage.txt
done
echo CHAIN132_DONE > chain133_done.txt; echo CHAIN132_DONE
