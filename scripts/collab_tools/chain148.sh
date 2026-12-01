#!/usr/bin/env bash
# Local chain (1 Dec ~06:35, NO training of its own): follows copy run m14 (m13 @2980 + vector teacher tv6 = XV1,
# 300 actor updates, rows XT_D2_VEC=0.30 / LAT=0.15 / TOP=0.2) and screens checkpoints as they appear:
#   laptop: vector table (14 commands) + straight 6.5 / 7 peaks  -> m14_vec.txt
#   Mars:   36-seed dashes 0 / 30 ms                              -> ps_gm14_<it>.txt, m14_dash.txt
cd "D:/inter iit/collab/tools"
PY="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
: > m14_dash.txt; : > m14_vec.txt
CMDS="3,0.5,0 3,1,0 3,0,0.5 2,0,1 1,0.5,0 5,0.5,0 5,0,0.5 5,0,1 6.5,0,0.5 5,0.5,0.5 5,0,0 3,0,0 0,0.5,0 0,0,0.5"
for it in ${M14_ITS:-3100 3200 3289}; do
  for i in $(seq 1 400); do mc "f=\$(ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m14/model_${it}_jit.pt 2>/dev/null | tail -n 1); [ -n \"\$f\" ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$f) )) -ge 40 ]" && break; mc "grep -qa 'm14 exit' claude_stab/m14.log" && break; sleep 20; done
  mc "cd claude_stab; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m14 | tail -n 1); [ -f \$L/model_${it}_jit.pt ] || exit 7; P=ckpt/pkg_m14_${it}_c70; mkdir -p \$P && cp \$L/model_${it}_jit.pt \$P/model_jit.pt && rm -rf \$P/params && cp -r ckpt/pkg_m11_2499_c70/params \$P/; find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; tmux has-session -t =claude_eg 2>/dev/null && exit 8; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 450 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m14_${it}_c70 bash tools/gsearch.sh gm14_$it c$it@id\"" || { echo "skip $it" >> m14_dash.txt; continue; }
  D="D:/inter iit/collab/sub_m14/c$it"; mkdir -p "$D"
  scp -q $K "mars@10.61.0.192:claude_stab/ckpt/pkg_m14_${it}_c70/model_jit.pt" "$D/final.pt" && cp "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m13_2980/deploy.yaml" "$D/deploy.yaml"
  PYTHONIOENCODING=utf-8 VC_JOBS=3 VC_CMDS="$CMDS" "$PY" -W ignore vec_scan.py "m14c$it=$D" 2>&1 | grep -E "^==|^\s+[+-][0-9]|RMS" >> m14_vec.txt
  PYTHONIOENCODING=utf-8 XL_SETS=flat XL_CMDS="6.5,0,0 7,0,0" XL_DUR=12 XL_NOISE=1 XL_JOBS=2 XL_TAG=m14c$it "$PY" -W ignore xt_list.py "m14c$it=$D/final.pt" 2>&1 | grep -E "^\s+\+(6.5|7.0)" | sed "s/^/   c$it top: /" >> m14_vec.txt
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gm14_$it.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gm14_$it.txt" > ps_gm14_$it.txt 2>&1; python ps_table.py ps_gm14_$it.txt | tail -1 >> m14_dash.txt
  grep -a "^delay" ps_gm14_$it.txt | sed 's/(per seed.*//' | cut -c1-170 >> m14_dash.txt
done
echo CHAIN148_DONE > chain148_done.txt
