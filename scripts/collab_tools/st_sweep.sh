#!/usr/bin/env bash
# Stepping-turn teacher sweep (26 Nov): build TurnTeacher variants on W3B-587 and run the turn-in-place gate.
# Usage: st_sweep.sh <tag> "<T sw h k kb wd>" ["..."] -> speed/st_<tag>.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; B=$C/pkg_w3b_587_c60
TAG=$1; shift
A=""
i=0
for v in "$@"; do
  i=$((i+1)); L=st${TAG}_$i; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  $PY tools/${TT:-turn_teacher.py} $B/model_587_jit.pt $P/model_jit.pt $v | tee -a speed/st_$TAG.txt
  A="$A $L=$P/model_jit.pt"
done
PYTHONPATH=$PWD $PY tools/yaw_gate.py speed/st_gate $A >> speed/st_$TAG.txt 2>&1
echo ST_DONE >> speed/st_$TAG.txt
