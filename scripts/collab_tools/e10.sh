#!/usr/bin/env bash
# Paired obstacle test (26 Nov): group E, measured law, obs-noise 1, noise seeds 0-9, for W3B-587 and the given policies.
# Then e10_cmp.py prints falls / self-contacts per policy and the paired discordance vs W3B. -> speed/e10.txt
# Usage: e10.sh <label>=<jit> [...]
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
W=$HOME/claude_stab/ckpt/pkg_w3b_587_c60/model_587_jit.pt
LABS="w3b"
for s in 0 1 2 3 4 5 6 7 8 9; do
  XARGS="--obs-noise 1 --noise-seed $s" LAW=measured bash tools/deva_sweep.sh e10_w3b_n$s $W 6 E > /dev/null 2>&1
  for a in "$@"; do
    L=${a%%=*}; J=${a#*=}
    XARGS="--obs-noise 1 --noise-seed $s" LAW=measured bash tools/deva_sweep.sh e10_${L}_n$s $J 6 E > /dev/null 2>&1
  done
done
for a in "$@"; do LABS="$LABS ${a%%=*}"; done
$PY tools/e10_cmp.py speed/deva_sweep $LABS > speed/e10.txt 2>&1
echo E10_DONE >> speed/e10.txt
