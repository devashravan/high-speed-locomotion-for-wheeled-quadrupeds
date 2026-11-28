#!/usr/bin/env bash
# Objective B check (c): a1e_919 cap 7, raw vs low-pass (0.7, 0.5) vs lead (0.3, 0.6) on the actions, flat 100 m,
# delay 0 / 30 ms, no push, 6 seeds. No training. -> speed/b1_lpf.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; RITH=$PWD/rith; OUT=speed/b1_lpf.txt
: > $OUT
B=$C/pkg_a1e_919_c70
LABS="raw"
mkdir -p speed/b1_lpf; rm -rf speed/b1_lpf/*
ln -sfn $B $C/pkg_b1f_raw
for V in "lp 0.7" "lp 0.5" "lead 0.3" "lead 0.6"; do
  set -- $V; L=$1$(echo $2 | tr -d .)
  P=$C/pkg_b1f_$L; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/lpf_wrap.py $B/model_jit.pt $P/model_jit.pt $1 $2 >> $OUT 2>&1 || { echo "BUILD FAILED $L" >> $OUT; }
  LABS="$LABS $L"
done
n=0
for L in $LABS; do
  U=$C/pkg_b1f_$L/model_jit.pt; [ -f $U ] || continue
  for lat in 0 30; do for s in 0 1 2 3 4 5; do
    O=speed/b1_lpf/${L}_l${lat}_p0_s$s
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $U --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 --heading-hold line \
        --cmd-vel max 0 0 --distance 100 --latency-ms $lat --out $HOME/claude_stab/$O > /dev/null 2>&1 ) &
    n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
  done; done
done
wait
$PY tools/delay_cmp.py speed/b1_lpf $LABS 2>&1 | grep -v "250 |" >> $OUT
echo "B1_LPF_DONE $(date +%H:%M)" >> $OUT
cat $OUT
