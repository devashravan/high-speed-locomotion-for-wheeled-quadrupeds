#!/usr/bin/env bash
# Objective A, full gate on the two safe wrapper settings (no training) vs raw YS3 at the same cap 7.0.
#   a3c8g  = swing brake 0.05,0.15,0.30,0.02,15 + rear thigh +0.03 / rear calf -0.08, offsets gated on the forward
#            command (0 below 3 m/s, full above 5 m/s)
#   a3c10g = same with rear calf -0.10
#   ys3c70 = raw YS3-620 at cap 7.0 (reference at the same cap)
# First a dash check that the gated versions equal the ungated ones at cap 7; then gate_final.sh (1 battery seed).
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/gate_a.txt
B=$C/pkg_ys3_c70
: > $OUT
mk() {  # mk <label> <offsets>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 0.05,0.15,0.30,0.02,15 $2 3.0,5.0 > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
}
mk a3c8g 0.03,-0.08
mk a3c10g 0.03,-0.10
rm -rf speed/ga_s0
echo "=== $(date +%H:%M) dash check (ungated: A3c8b15 6.04 held / 6.18 peak, A3c10b15 6.01 / 6.15)" >> $OUT
$PY tools/s0_eval.py speed/ga_s0 a3c8g=$C/pkg_y4_a3c8g/model_jit.pt a3c10g=$C/pkg_y4_a3c10g/model_jit.pt 2>/dev/null >> $OUT
NS=0 bash tools/gate_final.sh a3c8g $C/pkg_y4_a3c8g/model_jit.pt &
NS=0 bash tools/gate_final.sh a3c10g $C/pkg_y4_a3c10g/model_jit.pt &
wait
NS=0 bash tools/gate_final.sh ys3c70 $B/model_jit.pt
echo "GATE_A_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
