#!/usr/bin/env bash
# Objective B step 1a (27 Nov, the team lead "lets build B on this best one"; plan = 113_codex_reply.md section 4):
# base a1e_919 (cap 6 and cap 7) and both recovery teachers (teammate C a10_200, teammate B 8800 cap 6), flat 100 m dash at max
# command, actuator latency 0 / 30 ms, with no push and with the PS push (250 N x 0.1 s, 3 alternating sides), 6 seeds.
# No training. 10 evaluator processes at a time. -> speed/b1_delay.txt, raw runs speed/b1_delay/
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; RITH=$PWD/rith; OUT=speed/b1_delay.txt
: > $OUT
P=$C/pkg_a1e_919_c60; mkdir -p $P; cp $C/pkg_a1e_919_c70/model_jit.pt $P/; rm -rf $P/params; cp -r $C/pkg_ys3_620_c60/params $P/
n=0
for S in "b919c6 $C/pkg_a1e_919_c60/model_jit.pt" "b919c7 $C/pkg_a1e_919_c70/model_jit.pt" \
         "umang $C/pkg_umang_a10/model_jit.pt" "arpit $C/pkg_arpit_c6/model_jit.pt"; do
  set -- $S; L=$1; U=$2
  [ -f $U ] || { echo "MISSING $U" >> $OUT; continue; }
  for lat in 0 30; do for pf in 0 250; do for s in 0 1 2 3 4 5; do
    O=speed/b1_delay/${L}_l${lat}_p${pf}_s$s
    rm -rf $O
    PUSH=""; [ $pf -gt 0 ] && PUSH="--push-force $pf --push-dur 0.1 --push-count 3 --push-side alternate"
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $U --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 --heading-hold line \
        --cmd-vel max 0 0 --distance 100 --latency-ms $lat $PUSH \
        --out $HOME/claude_stab/$O > /dev/null 2>&1 ) &
    n=$((n+1)); [ $((n % 10)) -eq 0 ] && wait
  done; done; done
done
wait
$PY tools/delay_cmp.py speed/b1_delay b919c6 b919c7 umang arpit >> $OUT 2>&1
echo "B1_DELAY_DONE $(date +%H:%M)" >> $OUT
