#!/usr/bin/env bash
# Mars: E1 motor-budget statistics in the m30 training log (share of substeps >= 95 % per group, dual weights).
cd ~/claude_stab/m16p
grep -n "XT_D2_E_" train/stages/m30.env | head -30
tr '\r' '\n' < m30.log > /tmp/m30e.txt 2>/dev/null || zcat m30.log.gz | tr '\r' '\n' > /tmp/m30e.txt
for k in e_share95_hip e_share95_thigh e_share95_calf e_share95_wheel e_lam95_calf e_lam95_wheel e_sprint_c95_calf e_sprint_c95_wheel "e_lim:"; do
  grep -a "$k" /tmp/m30e.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*50<n;j++){a=0;c=0; for(i=j*50+1;i<=j*50+50&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k ":" s}'
done
