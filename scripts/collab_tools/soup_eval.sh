#!/usr/bin/env bash
# Mars: full gate set for a soup policy (the team lead 24 Nov night: "does a soup of the 81/93 model and the better-launch model
# keep both?"). stance_gate.sh (official + 10 noisy dashes at 1 s and 3 s stands, dip / launch thigh / speed / flat gap;
# group E noise-free + obstacle wheel-centre min), noisy E (obs-noise 1, single noise realisation, parent 18/18), official
# /93. Usage: soup_eval.sh <tag> <jit (relative to ~/claude_stab)>  -> log speed/soup_<tag>.txt
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; T=$1; J=$H/$2; LOG=$H/speed/soup_$T.txt
cd $H
{ echo "=== $(date +%H:%M) soup $T ($2)"
  bash tools/stance_gate.sh soup_$T $J
  XARGS="--obs-noise 1" LAW=measured bash tools/deva_sweep.sh nE_soup_$T $J 4 E
  $PY tools/sweep93.py speed/deva_sweep nE_soup_${T}_measured | head -1 | sed "s/^/noisyE /"
  LAW=measured bash tools/deva_sweep.sh soup_${T}_off $J 4
  $PY tools/sweep93.py speed/deva_sweep soup_${T}_off_measured | head -1
  echo "SOUP_DONE $T"; } >> $LOG 2>&1
