#!/usr/bin/env bash
# Local chain (30 Nov): screens of run m4 = the 6.5 m/s model m2a @2590 + the "calm whenever slow" teacher with the leg
# latch copied in (ub job 10559; teacher cg1 = pwrap ga=1.0:30:36:5,gl=2.5:4.5,cq=5:2.5,cqc=5; the team lead: "Train the
# 6.5 model"). Teacher, FLIPPED law: 6.490 / 6.084, obstacles 30 of 36, pushes 17 of 23, 30 ms contacts 12 of 12.
# Same steps as chain83.sh (plateau screen, flipped dashes, flipped obstacles seeds 0 1, flipped pushes seed 0).
RN=m4
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
# m4 trains on MARS (tmux claude_tr, tools/mars_m4.sh): wait for it there; the run folder is already on Mars.
sleep 5
for i in $(seq 1 400); do mc 'tmux has-session -t =claude_tr 2>/dev/null' || break; sleep 30; done
# chain90 (posture of m3 under the flipped law) holds the file default LEG_BRAKE_DEFAULT=mirror: wait for it to finish
for i in $(seq 1 240); do [ -f chain90_done.txt ] && break; sleep 20; done
mc 'ls $HOME/claude_stab/LEG_BRAKE_DEFAULT 2>/dev/null && { echo "LEG_BRAKE_DEFAULT still there - removing"; rm -f $HOME/claude_stab/LEG_BRAKE_DEFAULT; }; true'
mc "cd claude_stab; tail -3 payload_mars.log | cut -c1-160; grep -a ' exit [0-9]' $RN.log; grep -ac Traceback $RN.log; for k in d2_rmse_pteach_legs m3_rmse_quiet_legs m3_rmse_shake_legs m3_shake_frac d2_rmse_rest_legs; do echo \"\$k: \$(grep -a \"mean \$k loss\" $RN.log | awk '{print \$NF}' | awk 'NR%30==1' | tr '\n' ' ')\"; done" > ${RN}_end.txt 2>&1
cat ${RN}_end.txt | cut -c1-160
LAST=$(mc "ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1")
CK="2700 2770 2840 $LAST"; echo "checkpoints: $CK" | tee -a ${RN}_end.txt
waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_c* speed/d1/ps_* speed/hs_measured/ps_*; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
echo "=== PLATEAU law"; python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "^delay" ${RN}_screen_raw.txt | cut -c1-135
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
waitfree
PS=""; for M in $CK; do PS="$PS XT_PS_BASE=pkg_${RN}_${M}_c70 bash tools/psearch.sh m4f_$M s@gate=5:6;"; done
P=""; for M in $CK; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
for k in 1 2 3; do scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh && break; sleep 10; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS XT_SEEDS='0 1' bash tools/egj.sh m4f $P; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh m4d $P\"" || { echo "flipped batch not started"; exit 1; }
sleep 60
: > ${RN}_flip.txt
for M in $CK; do
  f=ps_m4f_$M
  for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "== $M (flipped braking)" >> ${RN}_flip.txt
  grep -a "^delay" $f.txt | cut -c1-150 >> ${RN}_flip.txt
  python ps_table.py $f.txt | tail -1 >> ${RN}_flip.txt
done
echo "=== FLIPPED law"; cat ${RN}_flip.txt | cut -c1-200
for f in egj_m4f egj_m4d; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-80
done
echo CHAIN88_DONE > chain88_done.txt; echo CHAIN88_DONE
