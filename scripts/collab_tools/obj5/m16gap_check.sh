#!/usr/bin/env bash
# Mars: is the M16 wheel-gap floor on in m30, and how often is it active?
cd ~/claude_stab/m16p
grep -n "XT_M16" train/stages/m30.env
tr '\r' '\n' < m30.log > /tmp/m30g.txt 2>/dev/null || zcat m30.log.gz | tr '\r' '\n' > /tmp/m30g.txt
for k in m16_gap_active_lag0 m16_gap_active_lag2 m16_gap_active_lag4 m2_gap_under205; do
  grep -a "$k" /tmp/m30g.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*50<n;j++){a=0;c=0; for(i=j*50+1;i<=j*50+50&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k ":" s}'
done
grep -a "Learning iteration" /tmp/m30g.txt | tail -1
