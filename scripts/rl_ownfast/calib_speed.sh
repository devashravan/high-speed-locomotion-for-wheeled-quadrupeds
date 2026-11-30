#!/usr/bin/env bash
# cmd -> steady speed of a policy on flat ground (flipped law, measured leg curve, noise) per action delay
# usage: calib.sh <policy_jit> <out_dir> [jobs]
P=$1; O=$2; J=${3:-12}; PY=${PY:-$HOME/.venvs/dhav-cpu/bin/python}
mkdir -p $O
for l in 0 10 15 20 30; do for v in 2.0 2.25 2.5 2.75 3.0 3.25 3.5 3.75 4.0 4.25 4.5 4.75 5.0 5.25 5.5 5.75 6.0 6.5; do echo "$v $l"; done; done | \
xargs -P $J -L 1 bash -c 'v=$0; l=$1; d='$O'/v${v}_l${l}; [ -f $d/timeseries.npz ] && exit 0; mkdir -p $d; env -u PYTHONPATH OMP_NUM_THREADS=1 '$PY' eval_critic/eval_critic_dhav1w.py --policy '$P' --name c --out $d --actuator-model measured --no-plot --obs-noise 1 --encoder-bias 0.015 --brake-flip --duration 14 --cmd-vel $v 0 0 --latency-ms $l > $d/run.log 2>&1'
echo calib done
