#!/usr/bin/env bash
cd $HOME/claude_stab/speed/deva_sweep
for d in ${*:-a1e_919_c70_n0_measured}; do
  echo "=== $d"; grep -n "FAIL" $d/summary.md | cut -c1-300 | head -20
done
