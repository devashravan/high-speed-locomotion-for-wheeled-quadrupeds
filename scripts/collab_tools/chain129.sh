#!/usr/bin/env bash
# Local chain (30 Nov, NO training): obstacle group (noise seeds 0-11) and push + delay groups (noise seeds 0 1 2) of
# ONE governed teacher package that already exists on Mars. Flipped law.  Usage: chain129.sh <label>  (pkg_ps_<label>)
# -> egj_q<label>.txt, egj_q<label>d.txt
cd "D:/inter iit/collab/tools"
L=${1:?teacher label}
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 1; waitfree
mc "$BUSY"; [ $? -eq 1 ] || { echo "Mars still busy: batch not started"; exit 1; }
S12='0 1 2 3 4 5 6 7 8 9 10 11'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && [ -f ckpt/pkg_ps_$L/model_jit.pt ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S12' bash tools/egj.sh q$L $L=pkg_ps_$L; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh q${L}d $L=pkg_ps_$L\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_q$L egj_q${L}d; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12
done
echo CHAIN129_DONE > chain129_done.txt; echo CHAIN129_DONE
