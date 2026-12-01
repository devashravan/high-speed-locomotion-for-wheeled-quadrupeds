#!/usr/bin/env bash
# Local chain (30 Nov ~22:27, NO training): m10 @2470 (best obstacle score of the screen): 36-seed dashes 0 / 30 ms ->
# ps_gw3_m10b.txt; pushes D,G seeds 0 1 2 -> egj_gw3d.txt; obstacle group on fresh noise seeds 6-11 for m10 @2470 and
# m8 @2450 -> egj_gw3.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
for i in $(seq 1 480); do [ -f chain142_done.txt ] && break; sleep 15; done
for i in $(seq 1 480); do mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m10_2470_c70 bash tools/gsearch.sh gw3_m10b m10b@id; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gw3d m10b=pkg_m10_2470_c70; XT_SEEDS='6 7 8 9 10 11' bash tools/egj.sh gw3 m10b=pkg_m10_2470_c70 m8=pkg_m8_2450_c70\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gw3_m10b.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/ps_gw3_m10b.txt" > ps_gw3_m10b.txt 2>&1; python ps_table.py ps_gw3_m10b.txt | tail -1 > gw3_dash.txt; echo "ps m10b" >> chain143_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gw3d.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gw3d.txt" > egj_gw3d.txt 2>&1; echo "egj_gw3d" >> chain143_stage.txt
for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gw3.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gw3.txt" > egj_gw3.txt 2>&1; echo "egj_gw3" >> chain143_stage.txt
echo CHAIN143_DONE > chain143_done.txt
