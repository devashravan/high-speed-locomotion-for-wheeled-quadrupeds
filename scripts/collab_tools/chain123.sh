#!/usr/bin/env bash
# Local chain (30 Nov ~13:35, NO training): the governed teacher g10b (lead + stride 10 % + hidden knee governor
# 0.95 / 0.1, Mars package pkg_ps_g10b from chain120) on the obstacle group (noise seeds 0-5) and on the push + delay
# groups (noise seeds 0 1 2), flipped law.                                   -> egj_gb.txt, egj_gbd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 1; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && [ -f ckpt/pkg_ps_g10b/model_jit.pt ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh gb g10b=pkg_ps_g10b; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gbd g10b=pkg_ps_g10b\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_gb egj_gbd; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12
done
echo CHAIN123_DONE > chain123_done.txt; echo CHAIN123_DONE
