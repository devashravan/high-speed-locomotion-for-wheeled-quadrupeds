#!/usr/bin/env bash
# Local chain (29 Nov, screens of run m1 = p2 @2160 trained to copy the hand-over wrapper mz_1 (p2 + command-gated
# tqwa @750 with hips out 0.03; 6.482 / 6.521) on every row commanded above 5; the team lead: "Yes, train m1 now").
#  1. wait for the ub job; copy diagnostics from its log                              -> tools/m1_copy.txt
#  2. copy checkpoints 2220 2250 2280 2310 2340 2370 2400 2430 2460 + last to Mars
#  3. Mars: 12-seed dashes at 0 / 30 ms + posture + duty                              -> tools/m1_screen.txt
# Mars part starts after chain53 (marker tools/egj_mq.txt); one evaluator batch at a time.
cd "D:/inter iit/collab/tools"
RN=m1
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 240); do
  n=$(bash ub_cmd.sh 'squeue -h -u $(id -un) | wc -l'); [ "$n" = 0 ] && break; sleep 30
done
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a ' exit [0-9]' $RN.log; grep -ac Traceback $RN.log; tail -2 \$(ls -t slurm_*.out | head -1) | cut -c1-200" > ${RN}_end.txt 2>&1
bash ub_cmd.sh "cd \$HOME/claude_stab; for k in s3_copy_rear_knee s3_copy_front_knee s3_copy_rear_thigh d2_rmse_pteach_legs d2_rmse_pteach_wheels d2_rmse_rest_legs d2_frac_pteach jbc_grad_ratio kl_ppo; do echo \"\$k: \$(grep -a \"\$k \" $RN.log | awk '{print \$NF}' | awk 'NR%20==1' | tr '\n' ' ' | cut -c1-140)\"; done" > ${RN}_copy.txt 2>&1
LAST=$(bash ub_cmd.sh "cd \$HOME/claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1")
CK="2220 2250 2280 2310 2340 2370 2400 2430 2460 $LAST"; echo "checkpoints: $CK" >> ${RN}_end.txt
bash ub_s3_fetch.sh $RN $CK | tail -3 >> ${RN}_end.txt 2>&1 || exit 1
for i in $(seq 1 720); do [ -f egj_mq.txt ] && break; sleep 20; done
sleep 20; waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
echo CHAIN54_DONE
