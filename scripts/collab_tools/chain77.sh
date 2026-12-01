#!/usr/bin/env bash
# Local chain (30 Nov, NO training), base s3d @2270, FLIPPED braking law. chain76 showed:
#   calm regime is safe on obstacles (command limit 4.5: 16 of 18, 3.5: 17 of 18; 7.0: 6-9 of 18)
#   "calm whenever slow" opens only if its wheel-speed window is reachable: ga 1.0:30:36 keeps the peak (6.189 / 6.069,
#   100 m 17.96 s, delayed contacts 2 of 12); ga 1.0:34:39 never opens (peak 4.14).
# So: obstacles for the variants that open.
#  a. obstacle group x noise seeds 0 1 for n1 n2 n3 n7                               -> egj_cn.txt
#       n1 ga 1:30:36 + cq 5:2.5 | n2 = n1 pitch-only shake | n3 ga 1:30:36 + cq 4:2.5 | n7 ga 1:30:36 alone
#  b. 12-seed dashes 0 / 30 ms for more settings                                     -> ps_cn.txt, cn_dash.txt
#       n4 ga .8:28:34 + cq 5:2 | n5 ga 1.2:31:37 + cq 5:2.5 | n6 ga 1:30:36 + cq 6:2.5 | n8 ga 1:30:36 + cq 5:1.5
#       n9 ga 1:30:36 + cq 3.5:2.5 | n10 ga .8:28:34 + cq 4:2, pitch only
#  c. obstacle group x noise seeds 0 1 for n4 n5 n6 n8 n9 n10                        -> egj_cn2.txt
#  d. push group x noise seed 0 for n1 n2 n3 and the base                            -> egj_cnd.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_s3d_2270_c70; T=cn
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_cr*; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
A="ga=1.0:30:36"
mk() { echo "bash tools/mkt.sh $1 $B '$2' | tail -1"; }
BUILD="$(mk cn1 "$A,cq=5:2.5"); $(mk cn2 "$A,cq=5:2.5,cqr=0"); $(mk cn3 "$A,cq=4:2.5"); $(mk cn7 "$A")"
mc "cd claude_stab && $BUILD" | cut -c1-60
V="${T}4@ga=0.8:28:34,cq=5:2.0 ${T}5@ga=1.2:31:37,cq=5:2.5 ${T}6@$A,cq=6:2.5 ${T}8@$A,cq=5:1.5 ${T}9@$A,cq=3.5:2.5 ${T}10@ga=0.8:28:34,cq=4:2.0,cqr=0"
P1="cn1=pkg_ps_cn1 cn2=pkg_ps_cn2 cn3=pkg_ps_cn3 cn7=pkg_ps_cn7"
P2="cn4=pkg_ps_cn4 cn5=pkg_ps_cn5 cn6=pkg_ps_cn6 cn8=pkg_ps_cn8 cn9=pkg_ps_cn9 cn10=pkg_ps_cn10"
D="crb=pkg_ps_crb cn1=pkg_ps_cn1 cn2=pkg_ps_cn2 cn3=pkg_ps_cn3"
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1' bash tools/egj.sh $T $P1; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1' bash tools/egj.sh ${T}2 $P2; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh ${T}d $D\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_$T ps_$T egj_${T}2 egj_${T}d; do
  for i in $(seq 1 400); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-118;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN77_DONE > chain77_done.txt; echo CHAIN77_DONE
