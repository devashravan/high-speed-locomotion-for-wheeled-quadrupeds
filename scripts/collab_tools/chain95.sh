#!/usr/bin/env bash
# Local chain (30 Nov, NO training): PHASE LEAD on the rear legs of the calm gait (pwrap ld / ldm). The physics audit shows
# the rear leg is still speeding up its backward sweep at touchdown (1.94 m/s at contact, 2.81 at lift-off; the front
# holds 2.7 throughout) and the rear tyre brakes with up to 60 N for the first fifth of the stance; lagging the rear
# leg lost 0.12 / 0.22 m/s on 29 Nov. Lead = out + ld * (out - previous action). m3 @2380, FLIPPED law, 12 seeds.
#   ldb base | ld1 rear thigh+knee 0.2 | ld2 0.4 | ld3 rear thigh only 0.2 | ld4 0.4 | ld5 0.6 | ld6 rear knee 0.3 | ld7 all legs 0.3
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=${1:-pkg_m3_2380_c70}; T=${2:-rs}
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="gate=5:6"
V="${T}b@$G ${T}1@ld=0.2,ldm=rtk ${T}2@ld=0.4,ldm=rtk ${T}3@ld=0.2,ldm=rt ${T}4@ld=0.4,ldm=rt ${T}5@ld=0.6,ldm=rt ${T}6@ld=0.3,ldm=rk ${T}7@ld=0.3,ldm=all"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "batch not started"; exit 1; }
sleep 60
f=ps_$T
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
echo "=== $f"; python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135
grep -a "PS_FAIL\|Traceback" $f.txt | head -3
echo CHAIN95_DONE > chain95_done.txt; echo CHAIN95_DONE
