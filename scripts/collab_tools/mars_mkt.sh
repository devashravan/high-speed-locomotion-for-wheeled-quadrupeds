#!/usr/bin/env bash
# Mars side (28 Nov): build a (possibly nested) posture-wrapper TEACHER package from a base package.
# Usage: mkt.sh <name> <base package dir name> "<specA>[+<specB>...]"   -> ckpt/pkg_ps_<name>/model_jit.pt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
N=${1:?name}; S=ckpt/${2:?base package}; SPEC=${3:-}
[ -f $S/model_jit.pt ] || { echo "MKT_FAIL missing $S"; exit 1; }
P=ckpt/pkg_ps_$N; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
IN=$S/model_jit.pt; k=0
IFS='+' read -ra STAGES <<< "$SPEC"; [ ${#STAGES[@]} -ge 1 ] || STAGES=("")
for ST in "${STAGES[@]}"; do
  k=$((k+1)); $PY -W ignore tools/pwrap.py $IN $P/stage$k.pt "$ST" || { echo "MKT_FAIL build stage $k"; exit 1; }
  IN=$P/stage$k.pt
done
cp $IN $P/model_jit.pt; echo "$SPEC" > $P/spec.txt
ls -la $P | awk '{print $5, $NF}'
