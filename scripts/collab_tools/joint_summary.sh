#!/usr/bin/env bash
# Per-joint requested-torque table for the lead candidates (existing hs_measured runs).
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
ls speed/hs_measured | grep -i -E "tqwa|tqf|ys3" | head -30
for L in $(ls speed/hs_measured | grep -i -E "^(tqwa_?750|tqf_?769|ys3_?620)" | sed "s/_vx.*//" | sort -u); do
  $PY evalhs/over95_table.py speed/hs_measured $L 2>&1
done
