#!/usr/bin/env bash
# Local chain (30 Nov ~21:20, NO training): the picked teacher qm = T3 with the launch boost on slopes only + the strict
# quiet-ground rule (qcalm q=1.1:2.0, v=4.4:5.0, cf=3.0). Flipped law.
#  1. obstacle group, noise seeds 0-11                                                 -> egj_gm.txt
#  2. 36-seed dashes 0 / 30 ms, posture, the team lead's eval                                 -> ps_gm_qm.txt, gm_dash.txt
#  3. push + delay groups, noise seeds 0 1 2                                           -> egj_gmd.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
mc "$BUSY"; [ $? -eq 1 ] || { echo "Mars still busy: batch not started"; exit 1; }
S12="0 1 2 3 4 5 6 7 8 9 10 11"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='$S12' bash tools/egj.sh gm qm=pkg_x_qm; XT_D1_NSEED=36 XT_PS_BASE=pkg_x_qm bash tools/gsearch.sh gm_qm qm@id; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gmd qm=pkg_x_qm\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gm.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gm.txt" > egj_gm.txt 2>&1; echo "egj_gm" >> chain139_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gm_qm.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/ps_gm_qm.txt" > ps_gm_qm.txt 2>&1; python ps_table.py ps_gm_qm.txt | tail -1 > gm_dash.txt; echo "ps qm" >> chain139_stage.txt
for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/egj_gmd.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/egj_gmd.txt" > egj_gmd.txt 2>&1; echo "egj_gmd" >> chain139_stage.txt
echo CHAIN139_DONE > chain139_done.txt; echo CHAIN139_DONE
