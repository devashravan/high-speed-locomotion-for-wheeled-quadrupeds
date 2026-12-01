#!/usr/bin/env bash
# Local chain (30 Nov, screens of run m2a; the team lead: "do it ... a good high speed which is ultra stable").
# m2a = m1 @2460 + flipped braking on 75 % of envs, self-contact termination on every tile, line hold on dash rows,
# pushes while sprinting, wheel-distance and knee terms, launch correction. Reference m1 @2460:
#   plateau: 6.523 / 6.472, flat distance 294.4 / 198.4, obstacles 99 of 108, push group 20 / 19 / 21, dip 4.4
#   flipped: 6.519 / 6.114, wheel contact in 0 / 34 of 36 dashes, obstacles 14 of 54
#  1. wait for the ub job; log series                                              -> tools/m2a_end.txt, m2a_log.txt
#  2. checkpoints +60 / +120 / +180 / +240 / +300 actor updates to Mars
#  3. plateau: 12-seed dash 0 / 30 ms + posture + duty                              -> tools/m2a_screen.txt
#  4. FLIPPED: 12-seed dash 0 / 30 ms per checkpoint (m1 @2460 in the same batch)   -> tools/ps_m2f_<ck>.txt, m2a_flip.txt
#  5. FLIPPED obstacle group x seeds 0 1 2                                          -> tools/egj_m2f.txt
#  6. plateau obstacle group x seeds 0 1 2                                          -> tools/egj_m2p.txt
#  7. plateau push group x seeds 0 1 2                                              -> tools/egj_m2d.txt
# One evaluator batch at a time.
cd "D:/inter iit/collab/tools"
RN=m2a
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
sleep 240
for i in $(seq 1 240); do
  n=$(bash ub_cmd.sh 'squeue -h -u $(id -un) | wc -l'); [ "$n" = 0 ] && break; sleep 30
done
bash ub_cmd.sh "cd \$HOME/claude_stab; grep -a ' exit [0-9]' $RN.log; grep -ac Traceback $RN.log; tail -2 \$(ls -t slurm_*.out | head -1) | cut -c1-200" > ${RN}_end.txt 2>&1
bash ub_m2_peek.sh $RN > ${RN}_log.txt 2>&1
LAST=$(bash ub_cmd.sh "cd \$HOME/claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1")
CK="2530 2590 2650 2710 $LAST"; echo "checkpoints: $CK" >> ${RN}_end.txt
bash ub_s3_fetch.sh $RN $CK | tail -3 >> ${RN}_end.txt 2>&1 || exit 1
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh $RN $CK > /dev/null 2>&1
cat es_$RN.txt es_${RN}_over95.txt > ${RN}_screen_raw.txt 2>/dev/null
python ps_table.py ${RN}_screen_raw.txt | tee ${RN}_screen.txt
grep -a "disk low\|not exported\|Traceback" es_$RN.txt | head -3
waitfree
PS=""; for M in $CK; do PS="$PS XT_PS_BASE=pkg_${RN}_${M}_c70 bash tools/psearch.sh m2f_$M s@gate=5:6;"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 500 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=mirror; $PS XT_PS_BASE=pkg_m1_2460_c70 bash tools/psearch.sh m2f_ref s@gate=5:6\"" || exit 1
sleep 45; waitfree
: > ${RN}_flip.txt
for M in $CK ref; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_m2f_$M.txt" > ps_m2f_$M.txt 2>&1
  echo "== $M (flipped braking)" >> ${RN}_flip.txt
  grep -a "^delay" ps_m2f_$M.txt | cut -c1-110 >> ${RN}_flip.txt; grep -ao "finished.*" ps_m2f_$M.txt >> ${RN}_flip.txt
  python ps_table.py ps_m2f_$M.txt | tail -1 >> ${RN}_flip.txt
done
cat ${RN}_flip.txt | cut -c1-200
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
P=""; for M in $CK; do P="$P ${RN}_$M=pkg_${RN}_${M}_c70"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=mirror bash tools/egj.sh m2f $P; XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh m2p $P; XT_GROUP=D XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh m2d $P\"" || exit 1
sleep 45; waitfree
for b in m2f m2p m2d; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$b.txt" > egj_$b.txt 2>&1
  echo "== $b"; grep -a "measured" egj_$b.txt | cut -c1-70
done
echo CHAIN62_DONE
