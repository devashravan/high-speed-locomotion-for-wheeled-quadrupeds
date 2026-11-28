#!/usr/bin/env bash
# Battery groups D, G, H (noise seeds given, default 0 1) on candidate labels; failure reasons from summary.md.
# Usage: gh_run.sh "<label> ..."   (packages ckpt/pkg_<label>_c70)   -> speed/gh_<labels>.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
OUT=speed/gh_$(echo $1 | tr ' ' '_').txt; : > $OUT
for L in $1; do
  for ns in ${NS:-0 1}; do
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh gh_${L}_n$ns ckpt/pkg_${L}_c70/model_jit.pt 10 D,G,H
    D=speed/deva_sweep/gh_${L}_n${ns}_measured
    echo "=== $L noise seed $ns" >> $OUT
    grep -E "^\| *[DGH] *\|" $D/summary.md 2>/dev/null | grep -iv "pass *|$" | head -30 >> $OUT
    grep -E "FAIL|fail" $D/summary.md | grep -E "\b[DGH]\b" | cut -c1-200 | head -20 >> $OUT
    $PY tools/sweep93.py speed/deva_sweep gh_${L}_n${ns}_measured >> $OUT 2>&1
  done
done
echo GH_DONE >> $OUT
cat $OUT
