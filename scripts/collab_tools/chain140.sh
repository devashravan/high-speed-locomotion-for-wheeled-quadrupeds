#!/usr/bin/env bash
# Local chain (30 Nov ~21:20, NO training): the picked teacher qm = T3 with the launch boost on slopes only + the strict
# quiet-ground rule (qcalm q=1.1:2.0, v=4.4:5.0, cf=3.0). Flipped law.
#  1. obstacle group, noise seeds 0-11                                                 -> egj_gp.txt
#  2. 36-seed dashes 0 / 30 ms, posture, the team lead's eval                                 -> ps_gp_qp.txt, gp_dash.txt
#  3. push + delay groups, noise seeds 0 1 2                                           -> egj_gpd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
for i in $(seq 1 480); do mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
S12="0 1 2 3 4 5 6 7 8 9 10 11"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S12' bash tools/egj.sh gp qp=pkg_x_qp; XT_D1_NSEED=36 XT_PS_BASE=pkg_x_qp bash tools/gsearch.sh gp_qp qp@id; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gpd qp=pkg_x_qp\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gp.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gp.txt" > egj_gp.txt 2>&1; echo "egj_gp" >> chain140_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gp_qp.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/ps_gp_qp.txt" > ps_gp_qp.txt 2>&1; python ps_table.py ps_gp_qp.txt | tail -1 > gp_dash.txt; echo "ps qp" >> chain140_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gpd.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gpd.txt" > egj_gpd.txt 2>&1; echo "egj_gpd" >> chain140_stage.txt
echo CHAIN139_DONE > chain140_done.txt; echo CHAIN139_DONE
