#!/usr/bin/env bash
# Local chain (29 Nov, speed plan STAGE 3, screens of run s3a trained on ub; plan clause T3).
#  1. wait for the ub job to end; copy checkpoints 2210 / 2230 / 2250 / last (= 40 / 60 / 80 / 100 actor updates) to Mars
#  2. Mars: 12-seed dashes at 0 / 30 ms + dash posture + physics-rate duty   -> tools/s3a_screen.txt
#  3. Mars: obstacle group x noise seeds 0 1 2, plateau braking (p2: 53 of 54) -> tools/egj_s3a.txt
# One evaluator batch at a time.
cd "D:/inter iit/collab/tools"
RN=${1:-s3a}
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 60); do
  n=$(bash ub_cmd.sh 'squeue -h -u $(id -un) | wc -l'); [ "$n" = 0 ] && break; sleep 20
done
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a ' exit [0-9]' $RN.log; tail -3 \$(ls -t slurm_*.out | head -1) | cut -c1-200"
LAST=$(bash ub_cmd.sh "cd \$HOME/claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1")
CK="2210 2230 2250 $LAST"; echo "checkpoints: $CK"
bash ub_s3_fetch.sh $RN $CK | tail -3 || exit 1
waitfree
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
waitfree
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
P=""; for M in $CK; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh $RN $P\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$RN.txt" > egj_$RN.txt 2>&1
grep -a "measured\|fails:" egj_$RN.txt | cut -c1-200
echo CHAIN23_DONE
