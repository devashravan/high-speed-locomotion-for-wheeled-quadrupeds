#!/usr/bin/env bash
# Mars: m29 training progress, per-25-update block means of copy error to the teacher, contacts and W statistics.
L=~/claude_stab/m16p/m29.log
if [ ! -f $L ]; then echo "training finished (log gzipped)"; grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m29_eval.log 2>/dev/null; exit 0; fi
tr '\r' '\n' < $L > /tmp/m29full.txt
grep -a "Learning iteration" /tmp/m29full.txt | tail -1
grep -a "ETA" /tmp/m29full.txt | tail -1
for k in d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_frac_pteach b1_contact: w8_buf_mean w8_buf_min "w8_lo_eff" "Mean episode length"; do
  grep -a "$k" /tmp/m29full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*25<n;j++){a=0;c=0; for(i=j*25+1;i<=j*25+25&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.3f", a/c)}; print k ":" s}'
done
grep -a "Error\|Traceback" /tmp/m29full.txt | tail -2
grep -a TRAIN_EXIT $L
