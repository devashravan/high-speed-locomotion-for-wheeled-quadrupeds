#!/usr/bin/env bash
# Local chain (30 Nov ~14:10, NO training): the GATED knee governor (tools/gov9.py: estimator veto + shake gate, wheel
# band 24:30, exact input repair) on the lead + stride teachers. Base m3 @2380, flipped law.
#   k10 = t10 + governor 0.95 / 0.1     k15 = t15 + same     k10c / k15c = governor 0.98 / 0.0 (nearer the 35 % line)
#  1. 36-seed dashes 0 / 30 ms, posture, the team lead's eval                      -> ps_gk.txt, gk_dash.txt
#  2. obstacle group, noise seeds 0-11, k10                                 -> egj_gk.txt
#  3. push + delay groups, noise seeds 0 1 2, k10                           -> egj_gkd.txt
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
G="kh=1,kx=flex,ev=4.8:5.5,qg=4.0"
V="k10@$T10::kr=0.95,km=0.1,$G k15@$T15::kr=0.95,km=0.1,$G k10c@$T10::kr=0.98,km=0.0,$G k15c@$T15::kr=0.98,km=0.0,$G"
S12='0 1 2 3 4 5 6 7 8 9 10 11'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror XT_GOV=gov9.py; XT_D1_NSEED=36 XT_PS_BASE=pkg_m3_2380_c70 bash tools/gsearch.sh gk $V; XT_SEEDS='$S12' bash tools/egj.sh gk k10=pkg_ps_k10; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh gkd k10=pkg_ps_k10\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_gk egj_gk egj_gkd; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee gk_dash.txt; grep -a "PS_FAIL\|Traceback" $f.txt | head -3;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain124_stage.txt
done
echo CHAIN124_DONE > chain124_done.txt; echo CHAIN124_DONE
