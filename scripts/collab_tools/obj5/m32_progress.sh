#!/usr/bin/env bash
# Mars: m32 training progress, per-25-update block means.
L=~/claude_stab/m16p/m32.log
if [ -f $L ]; then
  tr '\r' '\n' < $L > /tmp/m32full.txt
  grep -a "Learning iteration" /tmp/m32full.txt | tail -1
  grep -a "ETA" /tmp/m32full.txt | tail -1
  for k in d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_frac_pteach "c1_calf_hip:" "b1_contact:" "m32_gap:" m32_gap_below_lag0 m32_gap_below_lag2 m32_gap_below_lag4 m32_gap_below_push m32_gap_d_mean m30_flex_over_share d2_frac_m32_cap d2_frac_m32_trim d2_rmse_m32_hold_wheels d2_rmse_m32_cap_wheels; do
    grep -a "$k" /tmp/m32full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*25<n;j++){a=0;c=0; for(i=j*25+1;i<=j*25+25&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k ":" s}'
  done
  grep -a "Error\|Traceback" /tmp/m32full.txt | tail -2
  grep -a TRAIN_EXIT $L
else
  echo "training finished (log gzipped)"
fi
echo "--- +100 check"; grep -a "start\|ZERO5_DONE\|EXIT" ~/claude_stab/obj5/m32_c100.log 2>/dev/null
echo "--- eval chain"; grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m32_eval.log 2>/dev/null
