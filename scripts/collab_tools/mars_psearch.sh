#!/usr/bin/env bash
# Mars side (28 Nov): posture wrapper search on e6 @2000, NO TRAINING. For each variant "<label>@<pwrap spec>":
# build ckpt/pkg_ps_<label> with tools/pwrap.py, then 12-seed dashes at 0 / 30 ms (peak, gaps), the dash posture
# (tools/posture_audit.py) and the team lead's eval at command 7 (limit shares, wheel speed max). One batch at a time.
# Usage: psearch.sh <batch> <label>@<spec> [...]      ("id@" = e6 unchanged)     Out: speed/ps_<batch>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/ps_$B.txt; : > $OUT
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "PS_FAIL disk low" >> $OUT; exit 1; }
while pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 15; done
C=$H/ckpt; S=$C/${XT_PS_BASE:-pkg_e6_2000_c70}; POL=""; LAB=""
[ -f $S/model_jit.pt ] || { echo "PS_FAIL missing base $S" >> $OUT; exit 1; }
echo "base $S" >> $OUT
for V in "$@"; do
  L=ps_${V%%@*}; SPEC=${V#*@}; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
  $PY -W ignore tools/pwrap.py $S/model_jit.pt $P/model_jit.pt "$SPEC" >> $OUT 2>&1 || { echo "PS_FAIL build $L" >> $OUT; exit 1; }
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
