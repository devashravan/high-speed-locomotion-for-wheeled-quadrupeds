#!/usr/bin/env bash
# W3B-1 (26 Nov, ChatGPT Round 89): rear-only stance sweep on frozen W3A @528 (no training). Incremental rear hip layer
# (hip_wrap.py, front off) with rear gains 0.25 / 0.5 / 0.75 (cap 0.08 / 0.10 / 0.12 rad) on top of W3A, which already
# carries ~0.5. Posture sweep + 6 noisy dashes, then groups D (pushes) and E (obstacles) on 3 noise seeds, push audit vs
# W3A. All at cap 6.0. -> speed/w3b1_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/w3b1_gate.txt; S=ckpt/pkg_w3a_528_c60
mk() { P=ckpt/pkg_w3b1_$1; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; $PY tools/hip_wrap.py $S/model_528_jit.pt $P/model_jit.pt 0 0 $2 $3 2>&1 | grep -v "^\s*$" | tail -1 >> $LOG; }
echo "=== $(date +%H:%M) build" >> $LOG
mk r25 0.25 0.08
mk r50 0.50 0.10
mk r75 0.75 0.12
A="w3a=$HOME/claude_stab/$S/model_528_jit.pt"; for L in r25 r50 r75; do A="$A w3b1_$L=$HOME/claude_stab/ckpt/pkg_w3b1_$L/model_jit.pt"; done
echo "=== $(date +%H:%M) posture" >> $LOG; $PY tools/p1_sweep.py speed/p1 $A >> $LOG 2>&1
echo "=== $(date +%H:%M) launch / dash" >> $LOG; $PY tools/launch_eval.py speed/launch_teach $A >> $LOG 2>&1
for L in w3a r25 r50 r75; do
  if [ $L = w3a ]; then J=$HOME/claude_stab/$S/model_528_jit.pt; N=w3a528; else J=$HOME/claude_stab/ckpt/pkg_w3b1_$L/model_jit.pt; N=w3b1_$L; fi
  for ns in 0 1 2; do
    [ $L = w3a ] && continue      # W3A's full cap-6.0 batteries already exist (w3a_528_c60_n*)
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${N}_DE_n$ns $J 8 D,E
    { $PY tools/sweep93.py speed/deva_sweep ${N}_DE_n${ns}_measured | head -1
      $PY tools/selfcol_pairs.py speed/deva_sweep/${N}_DE_n${ns}_measured | tail -1
      $PY tools/push_audit.py speed/deva_sweep w3a_528_c60_n${ns}_measured ${N}_DE_n${ns}_measured | tail -2; } >> $LOG 2>&1
  done
done
echo W3B1_DONE >> $LOG
