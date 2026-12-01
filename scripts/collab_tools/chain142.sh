#!/usr/bin/env bash
# Local chain (30 Nov ~22:15, NO training): screen of copy run m10 (teacher ub: full boost, strict quiet-ground rule,
# cf 3.5). Obstacle group seeds 0-5 for m10 @2499 and @2470 -> egj_gw2.txt; 36-seed dashes of @2499 -> ps_gw2_m10.txt;
# pushes D,G seeds 0 1 2 of @2499 -> egj_gw2d.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
S6="0 1 2 3 4 5"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S6' bash tools/egj.sh gw2 m10=pkg_m10_2499_c70 m10b=pkg_m10_2470_c70; XT_D1_NSEED=36 XT_PS_BASE=pkg_m10_2499_c70 bash tools/gsearch.sh gw2_m10 m10@id; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gw2d m10=pkg_m10_2499_c70 m9=pkg_m9_2499_c70\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gw2.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gw2.txt" > egj_gw2.txt 2>&1; echo "egj_gw2" >> chain142_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gw2_m10.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/ps_gw2_m10.txt" > ps_gw2_m10.txt 2>&1; python ps_table.py ps_gw2_m10.txt | tail -1 > gw2_dash.txt; echo "ps m10" >> chain142_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gw2d.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gw2d.txt" > egj_gw2d.txt 2>&1; echo "egj_gw2d" >> chain142_stage.txt
echo CHAIN142_DONE > chain142_done.txt
