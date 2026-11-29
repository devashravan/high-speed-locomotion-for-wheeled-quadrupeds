#!/usr/bin/env bash
# The team lead 27 Nov: "yes add 830 and 840". After the best-pick gates finish: the watcher's dash + stop check (cap 7, 6 seeds,
# derating off / STRONG) on a1d_830 and a1d_840. -> speed/a1_mid.txt
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; LOG=$H/speed/a1_mid.txt; cd $H
: > $LOG
while ! grep -q BEST_PICK_DONE speed/best_pick.txt 2>/dev/null; do sleep 20; done
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1d | tail -1)
for M in 830 840; do
  L=a1d_$M; P=$C/pkg_${L}_c70; mkdir -p $P; cp $R/model_${M}_jit.pt $P/model_jit.pt; rm -rf $P/params; cp -r $C/pkg_ys3_c70/params $P/
  { echo "=== $(date +%H:%M) $L dash cap 7"
    $PY tools/s0_eval.py speed/a1_s0 $L=$P/model_jit.pt 2>/dev/null | tail -n +2
    $PY tools/peak_seeds.py speed/a1_s0 $L | tail -n +2
    XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=10 $PY tools/stop_eval.py speed/a1_stops $L=$P/model_jit.pt 2>/dev/null \
      | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}'; } >> $LOG 2>&1
done
echo MID_DONE >> $LOG
