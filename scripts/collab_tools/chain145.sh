#!/usr/bin/env bash
# Local chain (30 Nov ~23:25, NO training of its own): follows copy run m12 (m11 @2499 + teacher ub with the full
# stride, 300 actor updates) and screens checkpoints as they appear: 36-seed dashes 0 / 30 ms -> ps_gz2_<it>.txt,
# one line each in m12_dash.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
: > m12_dash.txt
for it in ${M12_ITS:-2560 2620 2680 2740 2800}; do
  for i in $(seq 1 400); do mc "f=\$(ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m12/model_${it}_jit.pt 2>/dev/null | tail -n 1); [ -n \"\$f\" ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$f) )) -ge 40 ]" && break; mc "grep -qa 'm12 exit' claude_stab/m12.log" && break; sleep 20; done
  mc "cd claude_stab; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m12 | tail -n 1); [ -f \$L/model_${it}_jit.pt ] || exit 7; P=ckpt/pkg_m12_${it}_c70; mkdir -p \$P && cp \$L/model_${it}_jit.pt \$P/model_jit.pt && rm -rf \$P/params && cp -r ckpt/pkg_m11_2499_c70/params \$P/; find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 500 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m12_${it}_c70 bash tools/gsearch.sh gz2_$it c$it@id\"" || { echo "skip $it"; continue; }
  sleep 45
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gz2_$it.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gz2_$it.txt" > ps_gz2_$it.txt 2>&1; python ps_table.py ps_gz2_$it.txt | tail -1 >> m12_dash.txt
  grep -a "^delay" ps_gz2_$it.txt | sed 's/(per seed.*//' | cut -c1-170 >> m12_dash.txt
done
echo CHAIN145_DONE > chain145_done.txt
