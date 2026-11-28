#!/usr/bin/env bash
# After probe P1 training: c1p_screen.sh on b1d_1076 and every saved checkpoint of the latest *_<run> dir.
# Usage: c1p_watch.sh <run>   Out: ~/claude_stab/speed/c1p_<run>.txt
set -u
RN=${1:-c1p1}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=speed/c1p_$RN.txt; : > $OUT
fail() { echo "C1P_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1)
[ -n "$R" ] || fail "no run dir *_$RN"
bash tools/c1p_screen.sh b1d_1076 $C/pkg_b1d_1076_c70/model_jit.pt 18 >> $OUT.log 2>&1 || fail "parent screen"
LABS="b1d_1076"; n=0
# corner trials start from probe c1p1 @1185: show its screen as the second reference
if [ "$RN" != c1p1 ]; then
  REF=$(ls -d speed/c1p_*_c1p1_1185 2>/dev/null | tail -1)
  [ -n "$REF" ] && [ -f "$REF/done.txt" ] || fail "missing the c1p1_1185 reference screen"
  LABS="$LABS ${REF#speed/c1p_}"
fi
for PT in $(ls $R/model_*.pt | grep -v _jit | sort -V); do
  M=$(basename $PT | sed -n "s/^model_\([0-9]*\)\.pt$/\1/p"); [ -n "$M" ] || continue
  J=$R/model_${M}_jit.pt; [ -f "$J" ] || fail "missing $J"
  L=${R##*/}_$M
  P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt || fail "copy $J"
  rm -rf $P/params; cp -r $C/pkg_b1d_1076_c70/params $P/ || fail "params $P"
  bash tools/c1p_screen.sh $L $P/model_jit.pt 18 >> $OUT.log 2>&1 || fail "screen $L"
  LABS="$LABS $L"; n=$((n+1))
  $PY tools/c1p_sum.py $LABS > $OUT.tmp 2>&1 || fail "summary $L"
  mv $OUT.tmp $OUT || fail "publish $L"
done
[ $n -gt 0 ] || fail "no checkpoints in $R"
echo "C1P_WATCH_DONE $(date +%H:%M)" >> $OUT
