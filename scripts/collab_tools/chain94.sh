#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The team lead watched m4's video: "it lifts the front leg high and strikes the
# ground hard ... i want the gait similar to our previous best gait like in p2 but i want speed increase without it".
# Physics audit (s3_gait.txt): m4's cruising speed is the SAME as m3's (held 6.09 both, 100 m 18.2 vs 18.0 s); its
# 6.47 "peak" is a bigger speed pulse inside each stride (front wheels land at 3.5 m/s vertically, peak load 3.2-3.7 x
# body weight, 63 % of the time fully airborne). So: can the calm p2-style gait (m3) itself go faster?
# Lead: on s3d a thigh rule acting at the closest approach of the same-side wheels (front thigh forward, rear thigh
# back) gave a REAL gain: held 6.279, 100 m 17.30 s, peak 6.411, wheel distance wider (324 mm) - but nose 6 deg up,
# wheels 43 rad/s, thighs 43 % at limit, unstable with delay. Map that neighbourhood on m3 @2380, FLIPPED law:
#  12-seed dashes 0 / 30 ms                                                     -> ps_rs.txt, rs_dash.txt
#   rsb base | rs1 thighs .5/.5 at 0.27 m (the lead) | rs2 rear thigh .5 only | rs3 front thigh .5 only
#   rs4 thighs .25/.25 | rs5 = rs1 + wheel cap 39.2:40 + front knee -.03 | rs6 constant rear thigh +.03, front knee -.03
#   rs7 = rs1 + wheel cap + pitch feedback (gain 2)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=${1:-pkg_m3_2380_c70}; T=${2:-rs}
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="gate=5:6"; Q="pgd=0.27,pgw=0.05,pgt=0.05"
V="${T}b@$G ${T}1@$G,pgtf=0.5,pgtr=0.5,$Q ${T}2@$G,pgtr=0.5,$Q ${T}3@$G,pgtf=0.5,$Q ${T}4@$G,pgtf=0.25,pgtr=0.25,$Q ${T}5@$G,pgtf=0.5,pgtr=0.5,$Q,wcap=39.2:40,fc=-0.03 ${T}6@$G,rt=0.03,fc=-0.03 ${T}7@$G,pgtf=0.5,pgtr=0.5,$Q,wcap=39.2:40,kpf=2,dead=0.0175,emax=0.06"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "batch not started"; exit 1; }
sleep 60
f=ps_$T
for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
echo "=== $f"; python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135
grep -a "PS_FAIL\|Traceback" $f.txt | head -3
echo CHAIN94_DONE > chain94_done.txt; echo CHAIN94_DONE
