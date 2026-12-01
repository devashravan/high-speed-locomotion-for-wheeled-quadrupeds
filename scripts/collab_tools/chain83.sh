#!/usr/bin/env bash
# Local chain (30 Nov): screens of run m3 = s3d @2270 + the "calm whenever slow" teacher copied in (ub job 10552;
# teacher cd7 = pwrap ga=1.0:30:36:5,cq=5:2.5,cqc=5; the team lead: "Yes, train 6.19 now").
# Teacher under the FLIPPED law: 6.189 / 6.068, obstacles at the top command 31 of 36, pushes 23 of 23.
# Base s3d @2270 under the FLIPPED law: 6.19 / 6.07, obstacles 22 of 54.
#  1. wait for the ub job; log series                                             -> m3_end.txt, m3_log.txt
#  2. checkpoints 2380 2450 2520 + last to Mars
#  3. PLATEAU: 12-seed dash 0 / 30 ms + posture + duty (builds the packages)       -> m3_screen.txt
#  4. FLIPPED: 12-seed dash 0 / 30 ms per checkpoint                               -> ps_m3f_<ck>.txt, m3_flip.txt
#  5. FLIPPED obstacle group x noise seeds 0 1                                     -> egj_m3f.txt
#  6. FLIPPED push group x noise seed 0                                            -> egj_m3d.txt
cd "D:/inter iit/collab/tools"
RN=m3
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
for i in $(seq 1 240); do
  n=$(bash ub_cmd.sh 'squeue -h -u $(id -un) | wc -l'); [ "$n" = 0 ] && break; sleep 30
done
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a ' exit [0-9]' $RN.log; grep -ac Traceback $RN.log; tail -2 \$(ls -t slurm_*.out | head -1) | cut -c1-200; for k in d2_rmse_pteach_legs m3_rmse_quiet_legs m3_rmse_shake_legs m3_shake_frac d2_rmse_rest_legs; do echo \"\$k: \$(grep -a \"mean \$k loss\" $RN.log | awk '{print \$NF}' | awk 'NR%30==1' | tr '\n' ' ')\"; done" > ${RN}_end.txt 2>&1
cat ${RN}_end.txt | cut -c1-160
LAST=$(bash ub_cmd.sh "cd \$HOME/claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1")
CK="2380 2450 2520 $LAST"; echo "checkpoints: $CK" | tee -a ${RN}_end.txt
bash ub_s3_fetch.sh $RN $CK | tail -3 >> ${RN}_end.txt 2>&1 || { echo "fetch failed"; exit 1; }
waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_c* speed/d1/ps_* speed/hs_measured/ps_*; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
echo "=== PLATEAU law"; python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "^delay" ${RN}_screen_raw.txt | cut -c1-135
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
waitfree
PS=""; for M in $CK; do PS="$PS XT_PS_BASE=pkg_${RN}_${M}_c70 bash tools/psearch.sh m3f_$M s@gate=5:6;"; done
P=""; for M in $CK; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
for k in 1 2 3; do scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh && break; sleep 10; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS XT_SEEDS='0 1' bash tools/egj.sh m3f $P; XT_GROUP=D XT_SEEDS='0' bash tools/egj.sh m3d $P\"" || { echo "flipped batch not started"; exit 1; }
sleep 60
: > ${RN}_flip.txt
for M in $CK; do
  f=ps_m3f_$M
  for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "== $M (flipped braking)" >> ${RN}_flip.txt
  grep -a "^delay" $f.txt | cut -c1-150 >> ${RN}_flip.txt
  python ps_table.py $f.txt | tail -1 >> ${RN}_flip.txt
done
echo "=== FLIPPED law"; cat ${RN}_flip.txt | cut -c1-200
for f in egj_m3f egj_m3d; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|EGJ_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; grep -a "measured \|EGJ_" $f.txt | cut -c1-80
done
echo CHAIN83_DONE > chain83_done.txt; echo CHAIN83_DONE
