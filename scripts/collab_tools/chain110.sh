#!/usr/bin/env bash
# Local chain (30 Nov ~12:55, NO training): after chain109, the push + delay / noise / gains groups (D, G) of the 15 %
# stride veto teacher t15 on noise seeds 0 1 2, flipped law, so that t10 and t15 have the same checks.  -> egj_tt15d.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
for i in $(seq 1 360); do [ -f chain109_done.txt ] && break; sleep 10; done
[ -f chain109_done.txt ] || { echo "chain109 never finished"; exit 1; }
sleep 2; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh tt15d t15=pkg_ps_t15\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_tt15d.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/egj_tt15d.txt" > egj_tt15d.txt 2>&1
grep -a "measured \|EGJ_" egj_tt15d.txt | cut -c1-140; grep -a "FAIL" egj_tt15d.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12
echo CHAIN110_DONE > chain110_done.txt; echo CHAIN110_DONE
