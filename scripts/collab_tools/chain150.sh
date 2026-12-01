#!/usr/bin/env bash
# 1 Dec: wait for Mars dsearch batch dm (t1 / t2 + m14 dashes), fetch results. No training.
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
for i in $(seq 1 720); do
  mc "grep -qa 'EGJ_DONE' claude_stab/speed/egj_dm.txt 2>/dev/null" && [ ! -f egj_dm.txt ] && mc "cat claude_stab/speed/egj_dm.txt" > egj_dm.txt && echo "obstacles fetched $(date +%H:%M)"
  mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_dm.txt 2>/dev/null" && [ ! -f ps_dm.txt ] && mc "cat claude_stab/speed/ps_dm.txt" > ps_dm.txt && echo "dashes fetched $(date +%H:%M)"
  mc "grep -qa 'DS_ALL_DONE\|PS_FAIL\|EGJ_FAIL' claude_stab/speed/ps_dm.txt claude_stab/speed/egj_dm.txt claude_stab/speed/egj_dmp.txt 2>/dev/null" && break
  mc "tmux has-session -t =claude_eg 2>/dev/null" || { echo "claude_eg gone"; break; }
  sleep 30
done
mc "cat claude_stab/speed/egj_dm.txt" > egj_dm.txt; mc "cat claude_stab/speed/ps_dm.txt" > ps_dm.txt; mc "cat claude_stab/speed/egj_dmp.txt" > egj_dmp.txt
echo CHAIN150_DONE
