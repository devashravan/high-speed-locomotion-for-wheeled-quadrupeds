#!/usr/bin/env bash
# After the Objective D trial: screen the checkpoints after 5 and 15 updates (1080, 1090) with the same three tools
# and the same cases / seeds as the references b1d_1076 and a1e_919 (whose runs are already under speed/d1, speed/d2 and
# are reused, not re-run): d1_meas.py (turns, lateral, tracking, 12-seed floors at 0 / 30 ms), d2_delay.py (tracking
# and turns at 10 / 20 / 30 ms), d3_sweep.py (speed sweep -1 ... 7 at 0 / 20 ms, hard turns, turn posture).
# Usage: d4_watch.sh <run>   Out: speed/d4_<run>.txt
set -u
RN=${1:-d1a}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/d4_$RN.txt; : > $OUT
fail() { echo "D4_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1); [ -n "$R" ] || fail "no run dir"
BASE=$C/pkg_b1d_1076_c70
POL="b1d_1076=$BASE/model_jit.pt a1e_919=$C/pkg_a1e_919_c70/model_jit.pt"
for M in ${XT_D_PICK:-1080 1090}; do
  J=$R/model_${M}_jit.pt; [ -f "$J" ] || fail "checkpoint $M not exported (have: $(ls $R | grep -c jit) jit files)"
  P=$C/pkg_$(basename "$R")_${M}_c70; mkdir -p $P; cp $J $P/model_jit.pt || fail "copy"; rm -rf $P/params; cp -r $BASE/params $P/ || fail "params"
  POL="$POL ${RN}_$M=$P/model_jit.pt"
done
echo "run dir $R; policies: $POL" >> $OUT
echo "=== $(date +%H:%M) d1_meas" >> $OUT
XT_JOBS=16 $PY -W ignore tools/d1_meas.py speed/d1 $POL >> $OUT 2>&1 || fail "d1_meas"
echo "=== $(date +%H:%M) d2_delay" >> $OUT
XT_JOBS=16 $PY -W ignore tools/d2_delay.py speed/d2 $POL >> $OUT 2>&1 || fail "d2_delay"
echo "=== $(date +%H:%M) d3_sweep" >> $OUT
XT_JOBS=16 $PY -W ignore tools/d3_sweep.py speed/d1 $POL >> $OUT 2>&1 || fail "d3_sweep"
echo "=== $(date +%H:%M) posture, straight tracking runs and the 0 ms dashes" >> $OUT
XT_PA_CASE=T__,F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 >> $OUT 2>&1 || fail "posture"
find speed/d1 -name "*.log" -size -300k -delete
df -h / | tail -1 >> $OUT
echo "D4_WATCH_DONE $(date +%H:%M)" >> $OUT
