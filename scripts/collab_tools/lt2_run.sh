#!/usr/bin/env bash
# Launch teachers round 2 (25 Nov): stronger pitch feedback and pitch + front-forward combined. Cached runs of 'none'
# and 'pitch' are reused (same out dir). -> speed/launch_teach2.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; S=ckpt/pkg_w2a_469_c60
mk() { P=ckpt/pkg_lt_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY tools/launch_teacher.py $S/model_469_jit.pt $P/model_jit.pt $2 0 $3 $4 $5 2>&1 | grep -v "^\s*$" | tail -1; }
mk pitch07 pitch 0.7 6 0.025
mk pitch10 pitch 1.0 8 0.035
mk both both 0.35 4 0.015
mk both07 both 0.7 6 0.025
A=""; for L in none pitch pitch07 pitch10 both both07; do A="$A $L=$HOME/claude_stab/ckpt/pkg_lt_$L/model_jit.pt"; done
$PY tools/launch_eval.py speed/launch_teach $A > speed/launch_teach2.txt 2>&1
echo LT2_DONE >> speed/launch_teach2.txt
