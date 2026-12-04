#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
python fail_cells.py fdm26 fdx6 | grep -v "keys\|{'W'"
for W in 34 28; do
  for c in dash10 dash30 push20 push30; do python dash_cmp.py $c $W fdm26 fdx6 2>/dev/null; done
done
