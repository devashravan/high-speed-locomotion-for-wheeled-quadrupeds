#!/usr/bin/env bash
# Mars side (30 Nov): as psearch.sh, with a TWO-STAGE wrapper build for the motor-limit work. NO TRAINING.
# Variant "<label>@<pwrap spec>::<gov7 spec>": tools/pwrap.py on the base jit, then tools/gov7.py on the result (the
# hidden knee-request governor). Without "::..." it is a plain pwrap variant; "id" as pwrap spec = the base unchanged.
# Then, as psearch.sh: 36-seed dashes at 0 / 30 ms, dash posture, the team lead's eval at command 7 (share of time each motor
# is asked for >= 95 % of its limit, wheel speed max). One batch at a time.
# XT_GOV=gov9.py picks the governor builder of the second stage (default gov7.py).
# Usage: gsearch.sh <batch> <label>@<spec>[::<gov spec>] [...]        Out: speed/ps_<batch>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/ps_$B.txt; : > $OUT
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "PS_FAIL disk low" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
C=$H/ckpt; S=$C/${XT_PS_BASE:-pkg_m3_2380_c70}; POL=""; LAB=""
[ -f $S/model_jit.pt ] || { echo "PS_FAIL missing base $S" >> $OUT; exit 1; }
echo "base $S" >> $OUT
for V in "$@"; do
  L=ps_${V%%@*}; SPEC=${V#*@}; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
  PS=${SPEC%%::*}; GS=""; case "$SPEC" in *"::"*) GS=${SPEC#*::};; esac
  if [ "$PS" = "id" ] || [ -z "$PS" ]; then cp $S/model_jit.pt $P/stage1.pt
  else $PY -W ignore tools/pwrap.py $S/model_jit.pt $P/stage1.pt "$PS" >> $OUT 2>&1 || { echo "PS_FAIL build $L" >> $OUT; exit 1; }; fi
  if [ -n "$GS" ]; then $PY -W ignore tools/${XT_GOV:-gov7.py} $P/stage1.pt $P/model_jit.pt "$GS" >> $OUT 2>&1 || { echo "PS_FAIL gov $L" >> $OUT; exit 1; }
  else cp $P/stage1.pt $P/model_jit.pt; fi
  rm -f $P/stage1.pt
  POL="$POL $L=$P/model_jit.pt"; LAB="$LAB $L"
done
( n=0; for L in $LAB; do rm -rf speed/hs_measured/$L speed/hs_measured/$L.log
    bash evalhs/run_hs.sh $L $C/pkg_$L/model_jit.pt 7.0 & n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait; done; wait ) &
for L in $LAB; do rm -rf speed/d1/$L; done
XT_D1_KINDS=F XT_JOBS=${XT_JOBS:-13} $PY -W ignore tools/d1_meas.py speed/d1 $POL >> $OUT 2>&1
XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 $LAB >> $OUT 2>&1
for L in $LAB; do rm -rf speed/d1/$L; done
wait
$PY evalhs/over95_table.py speed/hs_measured $LAB >> $OUT 2>&1
for L in $LAB; do rm -rf speed/hs_measured/$L speed/hs_measured/$L.log; done
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $OUT
echo "PS_DONE $(date +%H:%M)" >> $OUT
