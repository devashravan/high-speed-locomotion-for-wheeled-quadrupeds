#!/usr/bin/env bash
# Moving-turn teacher sweep (26 Nov): turn_teacher_mt.py variants on W3B-587 (pure-yaw part = A3), moving-turn gate.
# Usage: mt_sweep.sh <tag> "<mv mvel hm km wcm>" [...]  -> speed/mt_<tag>.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; B=$C/pkg_w3b_587_c60
A3="0.4 1.0 0.06 1.5 1.0 1.0 1.3 1.0 0.5 1.0"
TAG=$1; shift
A=""
i=0
for v in "$@"; do
  i=$((i+1)); L=mt${TAG}_$i; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  echo "$L: $v" >> speed/mt_$TAG.txt
  $PY tools/turn_teacher_mt.py $B/model_587_jit.pt $P/model_jit.pt $A3 $v > /dev/null
  A="$A $L=$P/model_jit.pt"
done
PYTHONPATH=$PWD $PY tools/mt_gate.py speed/mt_gate $A >> speed/mt_$TAG.txt 2>&1
echo MT_DONE >> speed/mt_$TAG.txt
