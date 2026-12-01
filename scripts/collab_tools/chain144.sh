#!/usr/bin/env bash
# Local chain (30 Nov ~22:55, NO training): screen of copy run m11 (as m10 but WITHOUT the longer stride).
# 36-seed dashes 0 / 30 ms of @2470 and @2499 -> ps_gw4_<n>.txt, gw4_dash.txt; obstacle group seeds 0-5 of both ->
# egj_gw4.txt; pushes D,G seeds 0 1 2 of @2470 -> egj_gw4d.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m11_2470_c70 bash tools/gsearch.sh gw4_a a@id; XT_D1_NSEED=36 XT_PS_BASE=pkg_m11_2499_c70 bash tools/gsearch.sh gw4_b b@id; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh gw4 m11a=pkg_m11_2470_c70 m11b=pkg_m11_2499_c70; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gw4d m11a=pkg_m11_2470_c70 m11b=pkg_m11_2499_c70\"" || { echo "batch not started"; exit 1; }
sleep 60
: > gw4_dash.txt
for n in a b; do
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gw4_$n.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gw4_$n.txt" > ps_gw4_$n.txt 2>&1; python ps_table.py ps_gw4_$n.txt | tail -1 >> gw4_dash.txt; echo "ps $n" >> chain144_stage.txt
done
for f in egj_gw4 egj_gw4d; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1; echo "$f" >> chain144_stage.txt
done
echo CHAIN144_DONE > chain144_done.txt
