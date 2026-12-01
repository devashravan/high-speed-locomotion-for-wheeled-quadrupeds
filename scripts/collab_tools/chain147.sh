#!/usr/bin/env bash
# Local chain (1 Dec ~01:12, NO training of its own): follows copy run m13 (m12 @2740 + sideways teacher tl2,
# 300 actor updates, sideways rows XT_D2_LAT=0.4) and screens checkpoints as they appear:
#   laptop: pure sideways commands (vy_scan.py)                       -> m13_vy.txt
#   Mars:   36-seed dashes 0 / 30 ms                                  -> ps_gz3_<it>.txt, m13_dash.txt
cd "D:/inter iit/collab/tools"
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
: > m13_dash.txt; : > m13_vy.txt
for it in ${M13_ITS:-2800 2860 2920 2980 3040}; do
  for i in $(seq 1 400); do mc "f=\$(ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m13/model_${it}_jit.pt 2>/dev/null | tail -n 1); [ -n \"\$f\" ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$f) )) -ge 40 ]" && break; mc "grep -qa 'm13 exit' claude_stab/m13.log" && break; sleep 20; done
  mc "cd claude_stab; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m13 | tail -n 1); [ -f \$L/model_${it}_jit.pt ] || exit 7; P=ckpt/pkg_m13_${it}_c70; mkdir -p \$P && cp \$L/model_${it}_jit.pt \$P/model_jit.pt && rm -rf \$P/params && cp -r ckpt/pkg_m11_2499_c70/params \$P/; find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 450 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m13_${it}_c70 bash tools/gsearch.sh gz3_$it c$it@id\"" || { echo "skip $it"; continue; }
  D="D:/inter iit/collab/sub_m13/c$it"; mkdir -p "$D"
  scp -q $K "mars@10.61.0.192:claude_stab/ckpt/pkg_m13_${it}_c70/model_jit.pt" "$D/final.pt" && cp "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m12_2740/deploy.yaml" "$D/deploy.yaml"
  VS_JOBS=3 VS_CMDS="0.15 0.25 0.5 0.75 1.0 -0.5 -1.0" "$PY" -W ignore vy_scan.py "m13c$it=$D" 2>&1 | grep -a "^m13c" >> m13_vy.txt
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gz3_$it.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gz3_$it.txt" > ps_gz3_$it.txt 2>&1; python ps_table.py ps_gz3_$it.txt | tail -1 >> m13_dash.txt
  grep -a "^delay" ps_gz3_$it.txt | sed 's/(per seed.*//' | cut -c1-170 >> m13_dash.txt
done
echo CHAIN147_DONE > chain147_done.txt
