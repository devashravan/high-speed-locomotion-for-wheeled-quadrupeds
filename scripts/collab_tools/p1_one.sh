#!/usr/bin/env bash
# Mars side: ONE posture run for mars_p1_posture.sh / mars_msearch.sh (cwd = ~/claude_stab/rith).
# Args: <label> <jit> <case> <noise seed> <evaluator args ...>      Out dir: ~/claude_stab/${P1_DIR:-speed/p1}
lab=$1; jit=$2; case=$3; s=$4; shift 4
o=$HOME/claude_stab/${P1_DIR:-speed/p1}/$lab/${case}__s$s; mkdir -p $o
$HOME/venvs/dhav/bin/python scripts/eval_scenario_dhav1w.py --policy $jit --name p1 --out $o --noise-seed $s \
  --leg-curve measured --no-plot --seed 0 --obs-noise 1 --heading-hold line --duration 10 "$@" > $o/run.log 2>&1
