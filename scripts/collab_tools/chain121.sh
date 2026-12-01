#!/usr/bin/env bash
# Local chain (30 Nov ~13:20, NO training): WHEEL CAP on the speed-line and on the governed teachers (wheel <= 40 rad/s). Base m3 @2380, FLIPPED law, 36 noise seeds.
# Lead / stride / veto teacher of chain108 (tl, t10, t15) with the hidden rear-knee request governor on top
# (tools/gov7.py, built on Mars by tools/gsearch.sh = mars_gsearch.sh): dashes 0 / 30 ms, posture, the team lead's eval
# (share of time each motor is asked for >= 95 % of its limit, wheel speed max).           -> ps_gh.txt, gh_dash.txt
#   gl   = lead only + governor          g10 = lead + stride 10 % + governor     g15 = lead + stride 15 % + governor
#   g10b = as g10, governor 0.95 / 0.1   g10w = as g10 + front knee lag 0.2 (front wheel speed at touchdown)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
python -m py_compile gov7.py pwrap.py || { echo "syntax"; exit 1; }
sleep 1
sleep 2; waitfree
for k in 1 2 3; do scp -q $K gov7.py mars@10.61.0.192:claude_stab/tools/ && scp -q $K mars_gsearch.sh mars@10.61.0.192:claude_stab/tools/gsearch.sh && break; sleep 10; done
TL="ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
T10="ld=0.2,ldm=rt,agrt=0.10,gate=5:6,wg=30:36,evo=1,fc=-0.01,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
T15="ld=0.2,ldm=rt,agrt=0.15,gate=5:6,wg=30:36,evo=1,fc=-0.015,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
G="kr=0.93,km=0.2,kh=1,kx=flex"
V="t10c@$T10,wcap=38.0:39.0 t10d@$T10,wcap=38.6:39.4 t15c@$T15,wcap=38.0:39.0 g15c@$T15,wcap=38.0:39.0::$G g10bc@$T10,wcap=38.0:39.0::kr=0.95,km=0.1,kh=1,kx=flex"
waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=pkg_m3_2380_c70 bash tools/gsearch.sh gh $V\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gh.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/ps_gh.txt" > ps_gh.txt 2>&1
python ps_table.py ps_gh.txt | tee gh_dash.txt; grep -a "PS_FAIL\|Traceback" ps_gh.txt | head -3
echo CHAIN121_DONE > chain121_done.txt; echo CHAIN121_DONE
