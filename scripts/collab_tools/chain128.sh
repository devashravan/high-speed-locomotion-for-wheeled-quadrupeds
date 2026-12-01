#!/usr/bin/env bash
# Local chain (30 Nov ~14:10, NO training). the team lead: "a speed b/w 6.3 to 6.4 is acceptable to me without hitting limits
# and that 35% can be relaxed to 40%". Sweep of the gated knee governor (tools/gov9.py) towards a LIGHTER setting:
# cap = G x limit with G above 1 (the request starts a step above the line and falls under it inside the step).
# FOURTH batch: front knee 0.035 / 0.045 rad shorter at strength 1.20 / 1.25 (a25f = 0.025 at 1.25: peak 6.345, knee 31.9 %,
# wheel max 40.0, but typical wheel distance 5 mm under m3). Base m3 @2380, flipped law, 36 noise seeds, dashes 0 / 30 ms + posture + the team lead's eval.   -> ps_gp.txt, gp_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
python -m py_compile gov9.py pwrap.py || { echo "syntax"; exit 1; }
sleep 1; waitfree
for k in 1 2 3; do scp -q $K gov9.py mars@10.61.0.192:claude_stab/tools/ && scp -q $K mars_gsearch.sh mars@10.61.0.192:claude_stab/tools/gsearch.sh && break; sleep 10; done
T10="ld=0.2,ldm=rt,agrt=0.10,gate=5:6,wg=30:36,evo=1,fc=-0.01,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
T15="ld=0.2,ldm=rt,agrt=0.15,gate=5:6,wg=30:36,evo=1,fc=-0.015,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
G="km=0.0,kh=1,kx=flex,ev=4.8:5.5,qg=4.0"
TF35="ld=0.2,ldm=rt,agrt=0.10,gate=5:6,wg=30:36,evo=1,fc=-0.035,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
TF45="ld=0.2,ldm=rt,agrt=0.10,gate=5:6,wg=30:36,evo=1,fc=-0.045,qg=4.0,vg=5.6:6.4,ev=4.8:5.5"
V="b20f35@$TF35::kr=1.20,$G b25f35@$TF35::kr=1.25,$G b20f45@$TF45::kr=1.20,$G b25f45@$TF45::kr=1.25,$G"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror XT_GOV=gov9.py; XT_D1_NSEED=36 XT_PS_BASE=pkg_m3_2380_c70 bash tools/gsearch.sh gp $V\"" || { echo "batch not started"; exit 1; }
sleep 60
for i in $(seq 1 1200); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/ps_gp.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
mc "cat claude_stab/speed/ps_gp.txt" > ps_gp.txt 2>&1
python ps_table.py ps_gp.txt | tee gp_dash.txt; grep -a "PS_FAIL\|Traceback" ps_gp.txt | head -3
echo CHAIN128_DONE > chain128_done.txt; echo CHAIN128_DONE
