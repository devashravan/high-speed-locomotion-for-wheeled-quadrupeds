#!/usr/bin/env bash
# Local chain (30 Nov, NO training), base s3d @2270, FLIPPED braking law.
# Findings so far tonight: lanes dead, thigh guard dead, shake -> slower command alone does nothing on obstacles
# (cq 3:4: 8 / 9 of 18). Track layout (evalhs _track_builder.py): 3 m of flat run-up, first bar at 4 m, bars every
# 2 m; so at command 7 the robot meets the first obstacle while LAUNCHING flat out and re-launches after every hit.
# New teacher "calm whenever slow" (pwrap ga=D:W0:W1 + cq=L:C): the policy sees at most (wheel rolling speed + D) as
# its forward command until the wheels turn W0..W1 rad/s, and a pitch shake drops the seen command to C.
#  a. is the calm regime itself safe? s3d with command limit 4.5 and 3.5, obstacle group, noise seed 0   -> egj_capq.txt
#  b. 12-seed dashes 0 / 30 ms                                                      -> ps_cr.txt, cr_dash.txt
#       crb base | cr1 ga 1:30:36 + cq 5:2.5 | cr2 ga 1:34:39 + cq 5:2.5 | cr3 ga .7:34:39 + cq 5:2.5
#       cr4 ga 1:34:39 + cq 4:2.5 | cr5 ga 1:34:39 alone | cr6 ga 1.5:34:39 + cq 5:3 | cr7 = cr2 with pitch-only shake
#  c. obstacle group x noise seeds 0 1 2 for cr2 cr3 cr4 cr7 cr5                            -> egj_cr.txt
#  d. push group (23 cases) x noise seed 0 for cr2 cr7 and the base                     -> egj_crd.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_s3d_2270_c70; S=pkg_s3d_2270; T=cr
# stop my own running obstacle batch (shake-only teachers, no longer needed): my tmux session, then any evaluator whose
# working directory is inside ~/claude_stab (nobody else's processes)
mc 'tmux kill-session -t =claude_eg 2>/dev/null; sleep 3; for p in $(pgrep -u $(id -un) -f "eval_scenario_dhav1w"); do readlink /proc/$p/cwd 2>/dev/null | grep -q "/claude_stab" && kill $p; done; sleep 3; rm -rf $HOME/claude_stab/speed/deva_sweep/egj_sq*; echo "evaluators left: $(pgrep -u $(id -un) -fc eval_scenario_dhav1w)"; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh && break; sleep 10; done
mc "cd claude_stab/ckpt && N=\$(diff pkg_b1d_1076_c70/params/deploy.yaml pkg_b1d_1076_c75/params/deploy.yaml | head -1 | grep -o '^[0-9]*') && for c in 45 35; do rm -rf ${S}_c\$c; cp -r $B ${S}_c\$c; v=\$(echo \$c | sed 's/\(.\)\(.\)/\1.\2/'); sed -i \"\${N}s/7\.0/\$v/\" ${S}_c\$c/params/deploy.yaml; echo \"c\$c: \$(sed -n \"\${N}p\" ${S}_c\$c/params/deploy.yaml)\"; done" | cut -c1-60
G="gate=5:6"
V="${T}b@$G ${T}1@ga=1.0:30:36,cq=5:2.5 ${T}2@ga=1.0:34:39,cq=5:2.5 ${T}3@ga=0.7:34:39,cq=5:2.5 ${T}4@ga=1.0:34:39,cq=4:2.5 ${T}5@ga=1.0:34:39 ${T}6@ga=1.5:34:39,cq=5:3 ${T}7@ga=1.0:34:39,cq=5:2.5,cqr=0"
P="${T}2=pkg_ps_${T}2 ${T}3=pkg_ps_${T}3 ${T}4=pkg_ps_${T}4 ${T}7=pkg_ps_${T}7 ${T}5=pkg_ps_${T}5"
D="${T}b=pkg_ps_${T}b ${T}2=pkg_ps_${T}2 ${T}7=pkg_ps_${T}7"
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0' bash tools/egj.sh capq c45=${S}_c45 c35=${S}_c35; XT_PS_BASE=$B bash tools/psearch.sh $T $V; XT_SEEDS='0 1 2' bash tools/egj.sh $T $P; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh ${T}d $D\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_capq ps_$T egj_$T egj_${T}d; do
  for i in $(seq 1 400); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${T}_dash.txt; grep -a "^delay" $f.txt | cut -c1-118;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-80;; esac
done
echo CHAIN76_DONE > chain76_done.txt; echo CHAIN76_DONE
