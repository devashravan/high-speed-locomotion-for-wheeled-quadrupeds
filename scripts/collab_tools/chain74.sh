#!/usr/bin/env bash
# Local chain (30 Nov, NO training): chain73 lost its ssh for a minute after the sq dash batch (which finished on Mars),
# and chain71's obstacle batch stopped on "disk low" (now 1.28 GB free after a clean-up). Redo from there, with retries:
#  1. fetch ps_sq.txt -> sq_dash.txt
#  2. obstacle group x noise seeds 0 1 2, FLIPPED braking, for the shake -> slower command teachers  -> egj_sq.txt
#  3. the command-limit bench of s3d @2270 (chain71.sh)
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
waitfree
T=sq
mc "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -qa "PS_DONE" ps_$T.txt || { echo "no dash results"; exit 1; }
P="${XT_C74_P:-${T}34=pkg_ps_${T}34 ${T}44=pkg_ps_${T}44 ${T}54=pkg_ps_${T}54 ${T}43=pkg_ps_${T}43 ${T}45=pkg_ps_${T}45}"
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P\"" || { echo "obstacle batch not started"; exit 1; }
sleep 45; waitfree
mc "cat claude_stab/speed/egj_$T.txt" > egj_$T.txt 2>&1
grep -a "measured \|EGJ_" egj_$T.txt | cut -c1-80
echo CHAIN74_SQ_DONE > chain74_done_$T.txt
[ "${XT_C74_CAP:-1}" = 1 ] && bash chain71.sh 2>&1 | tail -30
echo CHAIN74_DONE
