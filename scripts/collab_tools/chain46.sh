#!/usr/bin/env bash
# Local chain (29 Nov, screens of run s3d = start s3b @2260, hold target p2 @2160, teacher c / pkg_ps_tc7, label ramp 1;
# the team lead: "Yes, train s3d").
#  1. wait for the ub job to end; copy-fraction series from its log                 -> tools/s3d_copy.txt
#  2. copy ALL exported checkpoints to Mars
#  3. Mars: 12-seed dashes at 0 / 30 ms + dash posture + physics-rate duty           -> tools/s3d_screen.txt
#  4. Mars: obstacle group x noise seeds 0 1 2, plateau braking (p2: 53 of 54)       -> tools/egj_s3e.txt
#     (batch name s3e: egj_s3d.txt already holds s3c @2260's seeds 3-5)
# One evaluator batch at a time (waits for tmux sessions AND evaluator processes).
cd "D:/inter iit/collab/tools"
RN=s3d
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 90); do
  n=$(bash ub_cmd.sh 'squeue -h -u $(id -un) | wc -l'); [ "$n" = 0 ] && break; sleep 20
done
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a ' exit [0-9]' $RN.log; grep -ac Traceback $RN.log; tail -2 \$(ls -t slurm_*.out | head -1) | cut -c1-200"
bash ub_cmd.sh "cd \$HOME/claude_stab; for k in s3_copy_rear_knee s3_copy_front_knee s3_copy_rear_thigh s3_copy_rear_knee_off d2_rmse_pteach_legs d2_rmse_rest_legs jbc_grad_ratio; do echo \"\$k: \$(grep -a \"\$k \" $RN.log | awk '{print \$NF}' | awk 'NR%10==1' | tr '\n' ' ' | cut -c1-110)\"; done" > ${RN}_copy.txt 2>&1
cat ${RN}_copy.txt
CK=$(bash ub_cmd.sh "cd \$HOME/claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tr '\n' ' '")
echo "checkpoints: $CK"; [ -n "$CK" ] || exit 1
bash ub_s3_fetch.sh $RN $CK | tail -3 || exit 1
waitfree
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
P=""; for M in $CK; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh s3e $P\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3e.txt" > egj_s3e.txt 2>&1
grep -a "measured" egj_s3e.txt | cut -c1-60
echo CHAIN46_DONE
