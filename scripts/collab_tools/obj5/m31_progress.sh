#!/usr/bin/env bash
# Mars: m31 training progress, per-25-update block means.
L=~/claude_stab/m16p/m31.log
if [ -f $L ]; then
  tr '\r' '\n' < $L > /tmp/m31full.txt
  grep -a "Learning iteration" /tmp/m31full.txt | tail -1
  grep -a "ETA" /tmp/m31full.txt | tail -1
  for k in d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_frac_pteach "c1_calf_hip:" "b1_contact:" "m31_gap:" m31_gap_below_lag0 m31_gap_below_lag2 m31_gap_below_lag4 m31_gap_below_push m31_gap_d_mean m30_flex_over_share; do
    grep -a "$k" /tmp/m31full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*25<n;j++){a=0;c=0; for(i=j*25+1;i<=j*25+25&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k ":" s}'
  done
  grep -a "Error\|Traceback" /tmp/m31full.txt | tail -2
  grep -a TRAIN_EXIT $L
else
  echo "training finished (log gzipped)"
fi
echo "--- +100 check"; grep -a "start\|ZERO5_DONE\|EXIT" ~/claude_stab/obj5/m31_c100.log 2>/dev/null
echo "--- eval chain"; grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m31_eval.log 2>/dev/null
