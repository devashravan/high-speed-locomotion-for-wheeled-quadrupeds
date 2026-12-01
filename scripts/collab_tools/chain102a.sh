#!/usr/bin/env bash
# Local chain (30 Nov ~08:00, NO training; m5 still training): early 36-seed check of m5 @2500 at 0 / 30 ms, FLIPPED law.
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
M=${1:-2500}
sleep 2; waitfree
mc "cd claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m5 | tail -1); P=ckpt/pkg_m5_${M}_c70; mkdir -p \$P; cp \$R/model_${M}_jit.pt \$P/model_jit.pt; rm -rf \$P/params; cp -r ckpt/pkg_m3_2380_c70/params \$P/; ls \$P | tr '\n' ' '" | tail -1
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m5_${M}_c70 bash tools/psearch.sh m5e_$M s@gate=5:6\"" || { echo "batch not started"; exit 1; }
sleep 45
f=ps_m5e_$M
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 15; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
python ps_table.py $f.txt | tee m5e_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150
echo CHAIN102A_DONE > chain102a_done.txt; echo CHAIN102A_DONE
