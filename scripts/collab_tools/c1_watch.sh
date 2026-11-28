#!/usr/bin/env bash
# After C1 training: screen every saved checkpoint of the LATEST *_<run> dir (c1_screen.sh, one at a time, 18 jobs)
# against b1d_1076. Labels carry the run dir name, so older runs' results are never reused.
# Usage: c1_watch.sh <run>   Out: ~/claude_stab/speed/c1_<run>.txt
set -u
RN=${1:-c1}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=speed/c1_$RN.txt; : > $OUT
fail() { echo "C1_WATCH_FAIL $*" >> $OUT; exit 1; }
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN 2>/dev/null | tail -1)
[ -n "$R" ] || fail "no run dir *_$RN"
bash tools/c1_screen.sh b1d_1076 $C/pkg_b1d_1076_c70/model_jit.pt 18 >> $OUT 2>&1 || fail "parent screen"
LABS="b1d_1076"; n=0
for PT in $(ls $R/model_*.pt | grep -v _jit | sort -V); do
  M=$(basename $PT | sed -n "s/^model_\([0-9]*\)\.pt$/\1/p"); [ -n "$M" ] || continue
  J=$R/model_${M}_jit.pt; [ -f "$J" ] || fail "missing $J"
  L=${R##*/}_$M
  P=$C/pkg_${L}_c70; mkdir -p $P; cp $J $P/model_jit.pt || fail "copy $J"
  rm -rf $P/params; cp -r $C/pkg_b1d_1076_c70/params $P/ || fail "params $P"
  bash tools/c1_screen.sh $L $P/model_jit.pt 18 >> $OUT.log 2>&1 || fail "screen $L"
  LABS="$LABS $L"; n=$((n+1))
  $PY tools/c1_sum.py $LABS > $OUT.tmp 2>&1 || fail "summary $L"
  mv $OUT.tmp $OUT || fail "publish summary $L"
done
[ $n -gt 0 ] || fail "no checkpoints in $R"
echo "C1_WATCH_DONE $(date +%H:%M)" >> $OUT
