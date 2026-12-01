#!/usr/bin/env bash
# 1 Dec ~07:06: rerun of chain148's failed parts (Mars disk was low): dash of c3200 (package exists), then c3289 in full.
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
mc "cd claude_stab; find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; tmux has-session -t =claude_eg 2>/dev/null && exit 8; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 450 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m14_3200_c70 bash tools/gsearch.sh gm14_3200 c3200@id\""
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gm14_3200.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/ps_gm14_3200.txt" > ps_gm14_3200.txt 2>&1
M14_ITS=3289 bash chain148.sh
cat m14_dash_part1.txt > m14_dash_all.txt; python ps_table.py ps_gm14_3200.txt | tail -1 >> m14_dash_all.txt; grep -a "^delay" ps_gm14_3200.txt | sed 's/(per seed.*//' | cut -c1-170 >> m14_dash_all.txt; cat m14_dash.txt >> m14_dash_all.txt
echo CHAIN149_DONE > chain149_done.txt
