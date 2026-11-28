#!/usr/bin/env bash
# Mars: re-score the candidates on the distribution gate v2 (ChatGPT round 12 order), then the official noise-free /93 for the
# two candidates that lack one. Log: ~/claude_stab/speed/rescore.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/rescore.txt; touch $LOG
cd $H
RD=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed
last() { ls -d $RD/*_$1 2>/dev/null | grep -v killed | tail -1; }
declare -a C=(
  "a12_50:$H/ckpt/pkg_arm12_50_cap6/model_50_jit.pt"
  "b250:$(last arm15b)/model_250_jit.pt"
  "a16b_275:$(last arm16b)/model_275_jit.pt"
  "a16b_349:$(last arm16b)/model_349_jit.pt"
  "a17_349:$(last arm17)/model_349_jit.pt"
  "a16_300:$(last arm16)/model_300_jit.pt"
)
for spec in "${C[@]}"; do
  L=${spec%%:*}; J=${spec#*:}
  { echo "=== $(date +%H:%M) dist gate $L ($J)"; bash tools/dist_gate.sh $L "$J"; } >> $LOG 2>&1
done
for spec in "a16b_349:$(last arm16b):349" "a17_349:$(last arm17):349"; do
  IFS=: read L R N <<< "$spec"
  P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) official /93 $L"
    LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
    $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1
    $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_off_measured | tail -1; } >> $LOG 2>&1
done
echo RESCORE_DONE >> $LOG
