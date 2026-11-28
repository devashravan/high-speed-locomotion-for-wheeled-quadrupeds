#!/usr/bin/env bash
# Mars: paired noisy group-E spacing set (ChatGPT round 29): the team sweep's group E (18 cases = 6 terrains x 3 terrain
# seeds) with --obs-noise 1 and noise seeds 0, 1, 2 (--noise-seed), measured law. Same seeds for every policy, so parent
# and candidate are paired. Usage: nE_dist.sh <label> <policy jit> [jobs=3] [extra evaluator args...]
#   -> speed/deva_sweep/nEd_<label>_k{0,1,2}_measured/E/<case>; summarise with spacing_dist.py
set -u
H=$HOME/claude_stab; L=$1; J=$2; JOBS=${3:-3}; shift 3 2>/dev/null || shift $#
EXTRA="$*"
cd $H
for k in 0 1 2; do
  [ -d speed/deva_sweep/nEd_${L}_k${k}_measured/E ] && [ $(ls speed/deva_sweep/nEd_${L}_k${k}_measured/E | wc -l) -ge 18 ] && continue
  XARGS="--obs-noise 1 --noise-seed $k $EXTRA" LAW=measured bash tools/deva_sweep.sh nEd_${L}_k${k} $J $JOBS E
done
echo "NED_DONE $L"
