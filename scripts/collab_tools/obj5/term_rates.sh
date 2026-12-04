#!/usr/bin/env bash
# Mars: termination / contact rates per 50-update block from a (gzipped or plain) training log. Usage: term_rates.sh <log>
L=$1
if [[ $L == *.gz ]]; then zcat $L; else cat $L; fi | tr '\r' '\n' > /tmp/tr_full.txt
echo "keys mentioning termination / contact / calf:"
grep -a -o "[A-Za-z_/0-9]*\(Termination\|calf\|contact\)[A-Za-z_/0-9]*" /tmp/tr_full.txt | sort | uniq -c | sort -rn | head -30
for k in Episode_Termination/c1_calf_hip Episode_Termination/b1_contact Episode_Termination/base_contact Episode_Termination/fell_over "b1_contact:"; do
  grep -a "$k" /tmp/tr_full.txt | awk -v k="$k" '{v[NR]=$NF} END {n=NR; s=""; for(j=0;j*50<n;j++){a=0;c=0; for(i=j*50+1;i<=j*50+50&&i<=n;i++){a+=v[i];c++}; s=s sprintf(" %.4f", a/c)}; print k " (n=" n "):" s}'
done
