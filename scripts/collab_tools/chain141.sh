#!/usr/bin/env bash
# Local chain (30 Nov ~21:45, NO training): the trained m9 @2499 and three teachers that hold only rules a student can
# learn on flat rows (no slope switch): ua = full boost + strict rule cf 3.0, ub = the same with cf 3.5 (kerb fix),
# uc = half boost, cf 3.5.  Obstacle group, noise seeds 0-5.                              -> egj_gu.txt
#  then 36-seed dashes of m9 @2499 and ub                                                -> ps_gu_<n>.txt, gu_dash.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
S6="0 1 2 3 4 5"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S6' bash tools/egj.sh gu m9=pkg_m9_2499_c70 ua=pkg_x_ua ub=pkg_x_ub uc=pkg_x_uc; XT_D1_NSEED=36 XT_PS_BASE=pkg_m9_2499_c70 bash tools/gsearch.sh gu_m9 m9@id; XT_D1_NSEED=36 XT_PS_BASE=pkg_x_ub bash tools/gsearch.sh gu_ub ub@id\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gu.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gu.txt" > egj_gu.txt 2>&1; echo "egj_gu" >> chain141_stage.txt
: > gu_dash.txt
for n in m9 ub; do
  for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gu_$n.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/ps_gu_$n.txt" > ps_gu_$n.txt 2>&1; python ps_table.py ps_gu_$n.txt | tail -1 >> gu_dash.txt; echo "ps $n" >> chain141_stage.txt
done
echo CHAIN141_DONE > chain141_done.txt
