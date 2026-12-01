#!/usr/bin/env bash
# Local chain (30 Nov, NO training), base s3d @2270, FLIPPED braking. Takes over from chain74 (its obstacle batch for
# the shake teachers is running on Mars in tmux claude_eg).
#  1. wait, fetch egj_sq.txt (shake -> slower command teachers on obstacles)
#  2. FRONT KNEE GOVERNOR for the delayed flat contact: the calf target lead is capped at pgf - pgk * (extension
#     speed) whenever the same-side wheels are closing (pgd 0.8 = always in range), so the knee's own drive is gone
#     before its no-load speed (12.2 rad/s) and the PD brakes while braking torque still exists.
#     12-seed dashes 0 / 30 ms                                                  -> ps_kg.txt, kg_dash.txt
#       kgb base | kg1 1.5 - .125 w | kg2 1.2 - .15 w | kg3 .9 - .1 w | kg4 .5 - .05 w (28 Nov setting) | kg5 = kg2 on
#       the rear knees too | kg6 = kg1 + shake gate 5:4 | kg7 = kg2 + shake gate 5:4
#  3. the command-limit bench of s3d @2270 (chain71.sh)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 10; waitfree
mc "cat claude_stab/speed/egj_sq.txt" > egj_sq.txt 2>&1
grep -a "measured \|EGJ_" egj_sq.txt | cut -c1-80
B=pkg_s3d_2270_c70; T=kg
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="gate=5:6"; Q="pgd=0.8,pgw=0.1,pgv=0.5,pgt=0.05"
V="${T}b@$G ${T}1@$G,pgf=1.5,pgk=0.125,$Q ${T}2@$G,pgf=1.2,pgk=0.15,$Q ${T}3@$G,pgf=0.9,pgk=0.1,$Q ${T}4@$G,pgf=0.5,pgk=0.05 ${T}5@$G,pgf=1.2,pgr=1.2,pgk=0.15,$Q ${T}6@$G,pgf=1.5,pgk=0.125,$Q,cq=5:4 ${T}7@$G,pgf=1.2,pgk=0.15,$Q,cq=5:4"
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh $T $V\"" || { echo "dash batch not started"; exit 1; }
sleep 45; waitfree
mc "cat claude_stab/speed/ps_$T.txt" > ps_$T.txt 2>&1
python ps_table.py ps_$T.txt | tee ${T}_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_$T.txt | head -3
echo CHAIN75_KG_DONE > chain75_done_kg.txt
[ "${XT_C75_CAP:-1}" = 1 ] && bash chain71.sh 2>&1 | tail -30
echo CHAIN75_DONE
