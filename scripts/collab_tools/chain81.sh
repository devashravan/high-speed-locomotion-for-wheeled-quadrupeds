#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The team lead: "if that experiment on s3d ... would help also in the m series model
# where speed was 6.5+ then good". So: the "calm whenever slow" teacher on the 6.5 m/s model m2a @2590, FLIPPED law.
# Below command 5 the m series is the same calm p2 gait as s3d, and the rule never touches the sprint itself.
#  0. trunk shake Q of m2a's flat sprint at 0 / 10 / 20 / 30 ms delay                       -> qs_m2a.txt
#  1. 12-seed dashes 0 / 30 ms                                                            -> ps_cm.txt, cm_dash.txt
#       cmb base | cm7 ga 1:30:36 + cq 5:2.5 (the s3d teacher cs8) | cm7b same, window 27:33 (m2a's wheels top at 37)
#       cm1 ga 1:30:36, gq 1.2:2.2:2.8:.3, cq 5:2.8, cql 2.0 | cm3 same with window 27:33 and CF / C 2.5
#       cm9 ga 1:30:36 alone | cm6 cq 6:2.5 | cm4 cq 4:2.5
#  2. obstacle group x noise seeds 0 1 for cm7 cm7b cm1 cm3                                -> egj_cm.txt
#  3. push group x noise seed 0 for cmb cm7 cm1                                            -> egj_cmd.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m2a_2590_c70; T=cm
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_c* $HOME/claude_stab/speed/d1/ps_* $HOME/claude_stab/speed/hs_measured/ps_*; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && scp -q $K mars_qstat.py mars@10.61.0.192:claude_stab/tools/qstat.py && break; sleep 10; done
mc "cd claude_stab && rm -rf speed/qs && XT_QS_CASES='flat_c7 flat_c7_lat10 flat_c7_lat20 flat_c7_lat30' XT_JOBS=4 ~/venvs/dhav/bin/python -W ignore tools/qstat.py speed/qs m2a=\$PWD/ckpt/$B/model_jit.pt 2>&1 | cut -c1-170; rm -rf speed/qs" > qs_m2a.txt 2>&1
cat qs_m2a.txt
A="ga=1.0:30:36:5"; A2="ga=1.0:27:33:5"; C="cqc=5"
V="${T}b@gate=5:6 ${T}7@$A,cq=5:2.5,$C ${T}7b@$A2,cq=5:2.5,$C ${T}1@$A,gq=1.2:2.2:2.8:0.3,cq=5:2.8,cql=2.0,$C ${T}3@$A2,gq=1.2:2.2:2.5:0.3,cq=5:2.5,cql=2.0,$C ${T}9@$A ${T}6@$A,cq=6:2.5,$C ${T}4@$A,cq=4:2.5,$C"
P="${T}7=pkg_ps_${T}7 ${T}7b=pkg_ps_${T}7b ${T}1=pkg_ps_${T}1 ${T}3=pkg_ps_${T}3"
D="${T}b=pkg_ps_${T}b ${T}7=pkg_ps_${T}7 ${T}1=pkg_ps_${T}1"
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1' bash tools/egj.sh $T $P; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh ${T}d $D\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_$T egj_$T egj_${T}d; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-135;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN81_DONE > chain81_done.txt; echo CHAIN81_DONE
