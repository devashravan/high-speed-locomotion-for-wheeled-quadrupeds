#!/usr/bin/env bash
# Local: screen checkpoints of an Objective E run on Mars against the base: 12-seed dashes at 0 / 30 ms (peak, held,
# wheel gaps, falls / self-contacts), dash posture, and the team lead's eval at commands 6 / 7 with the physics-rate duty
# (time share >= 95 % / >= 98.5 %, longest burst, torque RMS, wheel speed max). One evaluator batch at a time.
# Usage: [XT_JOBS=8] e_screen.sh <run> <ckpt> [<ckpt> ...]      -> tools/es_<run>.txt (+ es_<run>_over95.txt), plots on
# the Desktop under torque_study\<run>_<ckpt>
cd "D:/inter iit/collab/tools"
RN=${1:?run}; shift; CK="$*"; [ -n "$CK" ] || { echo "no checkpoints"; exit 1; }
J=${XT_JOBS:-14}
bash mars_cmd.sh "cd claude_stab; RN=$RN; CK='$CK'; J=$J; NOWAIT=${XT_NOWAIT:-0};"' [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; [ "$NOWAIT" = 1 ] || while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ $((n + J)) -le 17 ] || { echo "too many evaluators: $n running + $J"; exit 1; }; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; BASE=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1); POL=""; LAB="";
for M in $CK; do JT=$R/model_${M}_jit.pt; [ -f $JT ] || { echo "checkpoint $M not exported"; exit 1; }; P=$C/pkg_${RN}_${M}_c70; mkdir -p $P; cp $JT $P/model_jit.pt; cp $R/model_${M}.pt $P/ 2>/dev/null; rm -rf $P/params; cp -r $BASE/params $P/; POL="$POL ${RN}_$M=$P/model_jit.pt"; LAB="$LAB ${RN}_$M"; done;
(n=0; for L in $LAB; do rm -rf speed/hs_measured/$L speed/hs_measured/$L.log; bash evalhs/run_hs.sh $L $C/pkg_${L}_c70/model_jit.pt 5.0 6.0 7.0 & n=$((n+1)); [ $((n % 4)) -eq 0 ] && wait; done; wait) &
XT_D1_KINDS=F XT_JOBS=$J $PY -W ignore tools/d1_meas.py speed/d1 d2g013509_1528=$BASE/model_jit.pt $POL; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 d2g013509_1528 $LAB; for L in $LAB; do find speed/d1 -path "*$L*" -name timeseries.npz -delete; done; find speed/d1 -name "*.log" -size -300k -delete; wait; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo "LABELS $LAB"; echo ES_DONE' > es_$RN.txt 2>&1
LABS=$(grep -a "^LABELS" es_$RN.txt | cut -d" " -f2-)
[ -n "$LABS" ] && XT_P0_OUT=es_${RN}_over95.txt bash p0_fetch.sh $LABS > /dev/null 2>&1
[ -n "$LABS" ] && bash mars_cmd.sh "cd claude_stab/speed && for L in $LABS; do rm -rf hs_measured/\$L hs_measured/\$L.log; done"
grep -a "disk low\|not exported\|Traceback\|FAILED" es_$RN.txt | head -3
python ws_table.py es_$RN.txt es_${RN}_over95.txt
