#!/usr/bin/env bash
# Local chain (30 Nov, NO training), base s3d @2270, FLIPPED braking law. chain77: "calm whenever slow" lifts obstacles
# at the TOP command from 22 of 54 to 31 of 36 (cn1: bars and step all pass; left: mixed, some blocks, one uneven).
# Shake measurement (mars_qstat.py): calm gait on flat Q <= 0.9, calm gait on obstacles median 1.1-2.0, sprint on flat
# 2.5-3.1 (6.1 with 30 ms delay). So a two-level threshold: the calm gait may speed up into the sprint only over quiet
# ground (Q < cql), the sprint is dropped only by a real hit (Q >= cq). All rules act only above command 5.
#  a. 12-seed dashes 0 / 30 ms                                                           -> ps_cs.txt, cs_dash.txt
#       cs1 cq 7:2.5 cql 1.7 | cs2 cq 6:2.5 cql 1.4 | cs3 cq 7:2.0 cql 1.7 | cs4 ga .8:28:34, cq 7:2.0 cql 1.7
#       cs5 cq 7:2.5 cql 2.2 | cs6 cq 5:2.5 cql 1.7 | cs7 cq 8:2.5 cql 1.7 | cs8 = cn1 gated above 5 (cq 5:2.5, no cql)
#  b. obstacle group x noise seeds 0 1 for cs1 .. cs7                                     -> egj_cs.txt
#  c. push group x noise seed 0 for cs1 cs3 cs8 and the base                              -> egj_csd.txt
#  d. obstacle group, command limit 3.0 and 2.5, noise seeds 0 1 (is slower even safer on blocks?)  -> egj_capr.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_s3d_2270_c70; S=pkg_s3d_2270; T=cs
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_cn* $HOME/claude_stab/speed/d1/ps_cn*; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
A="ga=1.0:30:36:5"; C="cqc=5"
V="${T}1@$A,cq=7:2.5,cql=1.7,$C ${T}2@$A,cq=6:2.5,cql=1.4,$C ${T}3@$A,cq=7:2.0,cql=1.7,$C ${T}4@ga=0.8:28:34:5,cq=7:2.0,cql=1.7,$C ${T}5@$A,cq=7:2.5,cql=2.2,$C ${T}6@$A,cq=5:2.5,cql=1.7,$C ${T}7@$A,cq=8:2.5,cql=1.7,$C ${T}8@$A,cq=5:2.5,$C"
P=""; for n in 1 2 3 4 5 6 7; do P="$P ${T}$n=pkg_ps_${T}$n"; done
D="crb=pkg_ps_crb ${T}1=pkg_ps_${T}1 ${T}3=pkg_ps_${T}3 ${T}8=pkg_ps_${T}8"
mc "cd claude_stab/ckpt && N=\$(diff pkg_b1d_1076_c70/params/deploy.yaml pkg_b1d_1076_c75/params/deploy.yaml | head -1 | grep -o '^[0-9]*') && for c in 30 25; do rm -rf ${S}_c\$c; cp -r $B ${S}_c\$c; v=\$(echo \$c | sed 's/\(.\)\(.\)/\1.\2/'); sed -i \"\${N}s/7\.0/\$v/\" ${S}_c\$c/params/deploy.yaml; echo \"c\$c: \$(sed -n \"\${N}p\" ${S}_c\$c/params/deploy.yaml)\"; done" | cut -c1-60
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1' bash tools/egj.sh $T $P; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh ${T}d $D; XT_SEEDS='0 1' bash tools/egj.sh capr c30=${S}_c30 c25=${S}_c25\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_$T egj_$T egj_${T}d egj_capr; do
  for i in $(seq 1 500); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-118;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN78_DONE > chain78_done.txt; echo CHAIN78_DONE
