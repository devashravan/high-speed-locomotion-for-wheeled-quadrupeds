#!/usr/bin/env bash
# Mars: which existing policy launches WITHOUT the nose dip? (arm 20e follow-up, 24 Nov evening). Per policy: official
# 40 m launch from the default 1 s stand + 3 noisy seeds (obs-noise 1), measured law; summarised by stance_gate.py
# (dip_deg = launch pitch peak, + = nose down; lthigh_p95; h_launch; t3 / t4). 2 evaluators at a time (the gate watcher
# runs too). Usage: launch_donor_exam.sh label=jit [label=jit ...]  -> speed/donor/<label>/
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/speed/donor; mkdir -p $O
run() {
  local out=$1 J=$2; shift 2
  [ -f $out/metrics.json ] && return
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$J" --name d --out $out --leg-curve measured --no-plot \
      --cmd-vel max 0 0 --distance 40 --heading-hold line --seed 0 "$@" > $out.log 2>&1 ) &
  [ $(jobs -r | wc -l) -ge 2 ] && wait -n
}
for a in "$@"; do
  L=${a%%=*}; J=${a#*=}; mkdir -p $O/$L
  run $O/$L/official $J
  for ns in 0 1 2; do run $O/$L/noisy_$ns $J --noise-seed $ns --obs-noise 1; done
done
wait
for a in "$@"; do
  L=${a%%=*}
  echo "== $L"
  $PY $H/tools/stance_gate.py $O/$L/official $O/$L/noisy_0 $O/$L/noisy_1 $O/$L/noisy_2 2>/dev/null | head -2 \
    | grep -o -E "^stance [a-z =0-9]+|h_launch [0-9.]+|dip_deg [-0-9.]+|lthigh_p95 [-0-9.]+|t3 [0-9.na]+|t4 [0-9.na]+" | tr "\n" " "
  echo
done
echo DONOR_DONE
