#!/usr/bin/env bash
# Mars: judges' battery /93 with observation noise at the GIVEN noise seeds for one policy (Codex 161: fresh seeds 3-5,
# paired with the base, to test whether a single bad seed repeats). Same steps as tools/d12_noisy.sh without the
# obstacle-gap pass. A seed whose summary.csv exists is not re-run; raw traces are deleted after each table.
# Usage: d12_seeds.sh <label> <jit> "<seed> <seed> ..."     Out: speed/d12s_<label>.txt
set -u
L=${1:?label}; J=${2:?jit}; SEEDS=${3:?seeds}
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
OUT=$H/speed/d12s_$L.txt; : > $OUT
[ "$(grep -c XARGS tools/deva_sweep.sh)" -ge 1 ] || { echo "D12_FAIL deva_sweep.sh has no XARGS" >> $OUT; exit 1; }
free_mb() { df -Pm / | awk 'NR==2 {print $4}'; }
[ "$(free_mb)" -ge 600 ] || { echo "D12_FAIL only $(free_mb) MB free" >> $OUT; exit 1; }
[ -f "$J" ] || { echo "D12_FAIL missing $J" >> $OUT; exit 1; }
while pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null; do sleep 15; done
for ns in $SEEDS; do
  D=speed/deva_sweep/${L}_nz${ns}_measured
  echo "=== $(date +%H:%M) battery seed $ns (obs noise on)" >> $OUT
  if [ ! -f $D/summary.csv ]; then
    rm -rf $D
    XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh ${L}_nz$ns $J 10
    $PY tools/selfcol_pairs.py $D 2>/dev/null | tail -1 > $D/selfcol.txt
    f=$(ls -d $D/A/* | head -1); grep -o "\"obs_noise\": [0-9.]*\|\"noise_seed\": [0-9a-z]*" $f/metrics.json | tr "\n" " " > $D/noise.txt
    grep -i "FAIL" $D/summary.csv | cut -d, -f1-5 > $D/fails.txt
    find $D \( -name "timeseries.npz" -o -name "run.log" \) -type f -delete
  fi
  $PY tools/sweep93.py speed/deva_sweep ${L}_nz${ns}_measured >> $OUT 2>&1
  cat $D/selfcol.txt $D/noise.txt >> $OUT 2>/dev/null; echo >> $OUT
  sed "s/^/    /" $D/fails.txt >> $OUT 2>/dev/null
done
df -h / | tail -1 >> $OUT
echo "D12S_DONE $(date +%H:%M)" >> $OUT
