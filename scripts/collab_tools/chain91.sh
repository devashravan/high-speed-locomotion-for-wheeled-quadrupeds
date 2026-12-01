#!/usr/bin/env bash
# Local chain (30 Nov, NO training). m4 (the 6.5 m/s line with the calm start) keeps 6.47-6.52 m/s, but under the
# FLIPPED law with 30 ms delay the same-side wheels still graze in 11-12 of 12 dashes, by only 6-10 mm (closest axle
# distance 162-166 mm, they touch at 172). Large constant offsets broke this gait (+-0.08 rad cost 2 m/s); SMALL ones
# may be enough to clear 10 mm. On m4 @<ck>, sprint only (gate 5 -> 6):
#  1. 12-seed dashes 0 / 30 ms                                                     -> ps_cw.txt, cw_dash.txt
#       cwb base | cw2 thighs -.02 / +.02 (front forward, rear back) | cw3 -.03 / +.03 | cw4 -.04 / +.04
#       cwr3 rear thigh +.03 only | cwf3 front thigh -.03 only | cwk front knee -.025 | cwk2 front knee -.025 + rear thigh +.02
# Usage: chain91.sh <checkpoint>   (default 2770)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m4_${1:-2770}_c70; T=cw
for i in $(seq 1 400); do [ -f chain88_done.txt ] && break; sleep 20; done
sleep 5; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="gate=5:6"
V="${T}b@$G ${T}2@$G,ft=-0.02,rt=0.02 ${T}3@$G,ft=-0.03,rt=0.03 ${T}4@$G,ft=-0.04,rt=0.04 ${T}r3@$G,rt=0.03 ${T}f3@$G,ft=-0.03 ${T}k@$G,fc=-0.025 ${T}k2@$G,fc=-0.025,rt=0.02"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "batch not started"; exit 1; }
sleep 60
f=ps_$T
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
echo "=== $f"; python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135
echo CHAIN91_DONE > chain91_done.txt; echo CHAIN91_DONE
