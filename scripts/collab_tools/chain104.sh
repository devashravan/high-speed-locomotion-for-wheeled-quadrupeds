#!/usr/bin/env bash
# Local chain (30 Nov ~08:10, NO training): OBSTACLE screen across checkpoints of run m5. Checkpoint 2500 has the
# teacher's flat numbers (36 seeds: 6.378 / 6.136, 100 m 17.69 / 18.87 s, wheel distance 287.0 / 178.9, 0 delayed
# contacts) but only 76 of 108 on the obstacle group (m3 85, teacher 91; 4 falls against 1). Obstacle scores of
# neighbouring checkpoints differ a lot (m3 run: 2380 85, 2450 82, 2520 and 2579 at a 75-81 rate), so screen them.
# Usage: chain104.sh <batch label> <ckpt> [<ckpt> ...]   -> egj_<label>.txt   (six noise seeds, FLIPPED law)
cd "D:/inter iit/collab/tools"
T=${1:?label}; shift; CK="$*"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 2; waitfree
mc "cd claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m5 | tail -1); for M in $CK; do P=ckpt/pkg_m5_\${M}_c70; [ -f \$R/model_\${M}_jit.pt ] || { echo \"missing \$M\"; continue; }; mkdir -p \$P; cp \$R/model_\${M}_jit.pt \$P/model_jit.pt; rm -rf \$P/params; cp -r ckpt/pkg_m3_2380_c70/params \$P/; done; ls -d ckpt/pkg_m5_* | tr '\n' ' '" | tail -1
P=""; for M in $CK; do P="$P m5_$M=pkg_m5_${M}_c70"; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_* speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh $T $P\"" || { echo "batch not started"; exit 1; }
sleep 60
f=egj_$T
for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
grep -a "measured \|EGJ_" $f.txt | cut -c1-110
echo CHAIN104_${T}_DONE > chain104_${T}_done.txt; echo CHAIN104_DONE
