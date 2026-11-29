#!/usr/bin/env bash
# P1 (25 Nov, the team lead go, ChatGPT Round 88): build the hip-correction teachers on W2A @469 (cap 6.0 package) and run the
# posture sweep. -> speed/p1_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/p1_gate.txt; S=ckpt/pkg_w2a_469_c60
mk() {  # label kf df kr dr
  P=ckpt/pkg_p1_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
  $PY tools/hip_wrap.py $S/model_469_jit.pt $P/model_jit.pt $2 $3 $4 $5 >> $LOG 2>&1
}
echo "=== $(date +%H:%M) P1 build" >> $LOG
mk k0     0    0    0    0
mk r025   0    0    0.25 0.04
mk r050   0    0    0.50 0.08
mk r075   0    0    0.75 0.12
mk r050f  0.25 0.08 0.50 0.08
A=""; for L in k0 r025 r050 r075 r050f; do A="$A $L=$HOME/claude_stab/ckpt/pkg_p1_$L/model_jit.pt"; done
echo "=== $(date +%H:%M) P1 sweep (w2a = unwrapped W2A @469 cap 6.0)" >> $LOG
$PY tools/p1_sweep.py speed/p1 w2a=$HOME/claude_stab/$S/model_469_jit.pt $A >> $LOG 2>&1
echo P1_DONE >> $LOG
