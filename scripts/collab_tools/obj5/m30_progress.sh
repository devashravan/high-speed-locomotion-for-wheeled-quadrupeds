#!/usr/bin/env bash
# Mars: m30 training progress, per-25-update block means, plus the +100 check / eval chain status.
L=~/claude_stab/m16p/m30.log
if [ -f $L ]; then
  tr '\r' '\n' < $L > /tmp/m30full.txt
  grep -a "Learning iteration" /tmp/m30full.txt | tail -1
  grep -a "ETA" /tmp/m30full.txt | tail -1
  for k in d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_frac_pteach "c1_calf_hip:" "b1_contact:" "b1_contact_fail:" "m30_flex_over_share" "m30_flex_excess" "limb_contact:" "Mean episode length" "Mean reward"; do
    grep -a "$k" /tmp/m30full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*25<n;j++){a=0;c=0; for(i=j*25+1;i<=j*25+25&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k ":" s}'
  done
  grep -a "Error\|Traceback" /tmp/m30full.txt | tail -2
  grep -a TRAIN_EXIT $L
else
  echo "training finished (log gzipped)"
fi
echo "--- +100 check"; cat ~/claude_stab/obj5/m30_c100.log 2>/dev/null | grep -a "start\|ZERO5_DONE\|EXIT"; ls ~/claude_stab/obj5/z5_runs/m30c_6100 2>/dev/null | wc -l
echo "--- eval chain"; grep -a "start\|DONE\|EXIT" ~/claude_stab/obj5/m30_eval.log 2>/dev/null
ls ~/claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m30/ 2>/dev/null | grep -o "model_[0-9]*_jit.pt" | tr '\n' ' '; echo
