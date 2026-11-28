#!/usr/bin/env bash
# Combined posture teachers (25 Nov): hip correction + launch both07. Posture sweep (p1_sweep) and launch comparison
# (launch_eval) against W2A. -> speed/combo_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/combo_gate.txt; S=ckpt/pkg_w2a_469_c60
mk() { P=ckpt/pkg_cb_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY tools/combo_teacher.py $S/model_469_jit.pt $P/model_jit.pt $2 $3 $4 $5 0.7 6 0.025 2>&1 | grep -v "^\s*$" | tail -1 >> $LOG; }
echo "=== $(date +%H:%M) combo build" >> $LOG
mk r050f 0.25 0.08 0.50 0.08
mk r075 0 0 0.75 0.12
A=""; for L in r050f r075; do A="$A cb_$L=$HOME/claude_stab/ckpt/pkg_cb_$L/model_jit.pt"; done
echo "=== $(date +%H:%M) launch" >> $LOG
$PY tools/launch_eval.py speed/launch_teach none=$HOME/claude_stab/ckpt/pkg_lt_none/model_jit.pt $A >> $LOG 2>&1
echo "=== $(date +%H:%M) posture sweep" >> $LOG
$PY tools/p1_sweep.py speed/p1 w2a=$HOME/claude_stab/$S/model_469_jit.pt $A >> $LOG 2>&1
echo COMBO_DONE >> $LOG
