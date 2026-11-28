#!/usr/bin/env bash
# Objective A: full gate at a declared cap of 6.5 on the best wrapper of step 1l vs raw YS3 at the same cap (no training).
#   f8b30c65 = pkg_y4_f8c5b30_c65: brake 0.05,0.15,0.30,0.02,30 + rear thigh +0.03 / rear calf -0.08 + front thigh +0.08 /
#              front calf -0.05, whole wrapper gated on the forward command (5.0 -> 6.0)
#   ys3c65   = pkg_y4_raw_c65: YS3-620 unmodified
# gate_final.sh (wheel gap, posture, launch, tracking, turn, transitions, battery seed 0), then obstacle group E for
# noise seeds 1-2 with the self-contact pairs. -> speed/gate_b.txt + speed/gate_final_<label>.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/gate_b.txt
: > $OUT
JA=$C/pkg_y4_f8c5b30_c65/model_jit.pt; JR=$C/pkg_y4_raw_c65/model_jit.pt
NS=0 bash tools/gate_final.sh f8b30c65 $JA &
NS=0 bash tools/gate_final.sh ys3c65 $JR &
wait
one() { for ns in 1 2; do XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh gb_$1_n$ns $2 10 E; done; }
one f8b30c65 $JA & one ys3c65 $JR & wait
echo "=== obstacle group E, noise seeds 1-2" >> $OUT
for v in f8b30c65 ys3c65; do for ns in 1 2; do
  $PY tools/sweep93.py speed/deva_sweep gb_${v}_n${ns}_measured 2>&1 | head -2 >> $OUT
  $PY tools/selfcol_pairs.py speed/deva_sweep/gb_${v}_n${ns}_measured 2>&1 | tail -4 >> $OUT
done; done
echo "GATE_B_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
