#!/usr/bin/env bash
# Local chain (30 Nov ~12:50, NO training): after chain108, a second bank of 36 dash seeds (noise seeds 36-71) at
# 0 / 30 ms for m3 @2380 and the four veto teachers, flipped law (Mars side: mars_tt2.sh).  -> ps_tt2.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
for i in $(seq 1 360); do [ -f chain108_done.txt ] && break; sleep 10; done
[ -f chain108_done.txt ] || { echo "chain108 never finished"; exit 1; }
sleep 2; waitfree
for k in 1 2 3; do scp -q $K d1_meas.py mars@10.61.0.192:claude_stab/tools/ && scp -q $K mars_tt2.sh mars@10.61.0.192:claude_stab/tools/tt2.sh && break; sleep 10; done
mc "cd claude_stab && \$HOME/venvs/dhav/bin/python -m py_compile tools/d1_meas.py && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg 'bash tools/tt2.sh'" || { echo "launch failed"; exit 1; }
sleep 60
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_tt2.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/ps_tt2.txt" > ps_tt2.txt 2>&1
grep -a "^delay\|^cruise\|PS_\|Traceback\|FAILED" ps_tt2.txt | cut -c1-420
echo CHAIN109_DONE > chain109_done.txt; echo CHAIN109_DONE
