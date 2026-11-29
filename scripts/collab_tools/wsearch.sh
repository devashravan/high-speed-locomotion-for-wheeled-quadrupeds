#!/usr/bin/env bash
# Wrapper search (28 Nov night, NO TRAINING): the base d2g @1528 + gov95.py variants, scored on the 12-seed dash at
# 0 / 30 ms (peak, held, wheel gaps), the dash posture, and the team lead's eval at commands 6 / 7 (request shares, wheel speed).
# One evaluator batch at a time (waits), XT_JOBS dash workers (default 14; use 8 while a training run is on the GPU).
# Usage: wsearch.sh <batch> <label>:<margin>:<mode>:<fade>:<guard>:<offsets>:<gate> [...]
#   margin  0.06 = requests projected to 94 % of the limit          mode   wheels | all | none
#   fade    wheel motoring torque faded out from this speed to 39.8 rad/s (0 = off)
#   guard   knee guard "m0,m1,m2,tp,B" or 0        offsets "rear thigh,rear calf[,front thigh,front calf]" rad or 0
#   gate    "lo,hi[,all]" forward-command gate of offsets (and guard) or 0
# -> tools/ws_<batch>.txt (dashes + posture), tools/ws_<batch>_over95.txt, plots in Desktop\torque_study\ws_<label>
cd "D:/inter iit/collab/tools"
B=${1:?batch}; shift
SPEC="$*"; [ -n "$SPEC" ] || { echo "no variants"; exit 1; }
J=${XT_JOBS:-14}
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes gov95.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; SPEC='$SPEC'; J=$J; NOWAIT=${XT_NOWAIT:-0};"' [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; [ "$NOWAIT" = 1 ] || while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done; n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ $((n + J)) -le 17 ] || { echo "too many evaluators: $n running + $J"; exit 1; }; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; S=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; POL=""; LAB="";
for V in $SPEC; do IFS=: read L MG MODE FADE GUARD OFFS GATE FREE <<< "$V"; P=$C/pkg_ws_$L; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY -W ignore tools/gov95.py $S/model_jit.pt $P/model_jit.pt $MG measured $MODE $FADE 0 "$GUARD" "$OFFS" "$GATE" "${FREE:-0}" > /dev/null || { echo "build failed $L"; exit 1; }; POL="$POL ws_$L=$P/model_jit.pt"; LAB="$LAB ws_$L"; done;
(n=0; for L in $LAB; do rm -rf speed/hs_measured/$L speed/hs_measured/$L.log; bash evalhs/run_hs.sh $L $C/pkg_$L/model_jit.pt 6.0 7.0 & n=$((n+1)); [ $((n % 4)) -eq 0 ] && wait; done; wait) &
XT_D1_KINDS=F XT_JOBS=$J $PY -W ignore tools/d1_meas.py speed/d1 $POL; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 d2g013509_1528 $LAB; for L in $LAB; do find speed/d1 -path "*$L*" -name timeseries.npz -delete; done; find speed/d1 -name "*.log" -size -300k -delete; wait; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; echo "LABELS $LAB"; echo WS_DONE' > ws_$B.txt 2>&1
LABS=$(grep -a "^LABELS" ws_$B.txt | cut -d" " -f2-)
[ -n "$LABS" ] && XT_P0_OUT=ws_${B}_over95.txt bash p0_fetch.sh $LABS > /dev/null 2>&1
# the plots and tables are on the laptop now: free the Mars copies (each batch is ~90 MB)
[ -n "$LABS" ] && bash mars_cmd.sh "cd claude_stab/speed && for L in $LABS; do rm -rf hs_measured/\$L hs_measured/\$L.log d1/\$L; done"
grep -a "disk low\|build failed\|Traceback" ws_$B.txt | head -3
python ws_table.py ws_$B.txt ws_${B}_over95.txt
