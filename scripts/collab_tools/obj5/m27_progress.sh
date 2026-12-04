#!/usr/bin/env bash
# Mars: m27 training progress, per-25-update block means of the launch-lane stats and a few health stats.
L=~/claude_stab/m16p/m27.log
if [ ! -f $L ]; then echo "training finished (log gzipped)"; grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m27_eval.log 2>/dev/null; exit 0; fi
tr '\r' '\n' < $L > /tmp/m27full.txt
grep -a "Learning iteration" /tmp/m27full.txt | tail -1
grep -a "ETA" /tmp/m27full.txt | tail -1
for k in m27_vx_1s m27_vx_2s m27_win_pitch_over m27_win_pitch: m27_win_h: b1_contact: "Mean episode length" d2_rmse_pteach_legs d2_rmse_m27_launch_legs "Mean action noise std"; do
  grep -a "$k" /tmp/m27full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*25<n;j++){a=0;c=0; for(i=j*25+1;i<=j*25+25&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.3f", a/c)}; print k ":" s}'
done
grep -a TRAIN_EXIT $L
grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m27_eval.log 2>/dev/null
