#!/usr/bin/env bash
# Training machine (autopilot): team battery (groups A-H, 114 cases x 3 course seeds) on noise seeds NS (default 0 1 2)
# for label=pkg_dir pairs (pkg dir under ~/claude_stab/ckpt with model_jit.pt + deploy.yaml); measured leg curve,
# flipped braking, sensor noise 1. Bars / step / mixed are run (same script) but must be EXCLUDED when counting.
# Usage: qualify_ckpt.sh <out_tag> label=pkg [...]     Out: ~/claude_stab/smooth_opt/qual_<out_tag>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; O=$H/smooth_opt; cd $H
export XT_LEG_BRAKE=mirror
TAG=$1; shift
OUT=$O/qual_$TAG.txt; : > $OUT
for ns in ${NS:-0 1 2}; do
  for V in "$@"; do
    L=${V%%=*}; P=${V#*=}
    [ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 705 ] || { echo "QUAL_FAIL disk low" >> $OUT; exit 1; }
    T=qk_${TAG}_${L}_n$ns; D=speed/deva_sweep/${T}_measured; rm -rf $D
    XARGS="--obs-noise 1 --noise-seed $ns --no-timeseries" LAW=measured bash tools/deva_sweep.sh $T $H/ckpt/$P/model_jit.pt 18
    echo "== $T" >> $OUT
    $PY tools/sweep93.py speed/deva_sweep ${T}_measured >> $OUT 2>&1
    grep -i "FAIL" $D/summary.csv | cut -d, -f1-5 | sed "s/^/      /" >> $OUT
    cp $D/summary.csv $O/summary_${T}.csv
    rm -rf $D speed/deva_sweep_${T}_measured.log
  done
done
echo "QUAL_DONE $(date +%H:%M)" >> $OUT
