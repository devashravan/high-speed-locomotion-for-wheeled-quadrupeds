#!/usr/bin/env bash
# Laptop (5 Dec): physics-rate logged dashes of m36b @6997 for the torque study: command 7 (deploy max), W 34,
# action delay 0 / 5 / 10 / 15 / 20 ms, seeds 1-2, two evaluators at a time (existing runs reused).
cd "/d/inter iit/collab/obj5"
source rt_run.sh
J=()
for L in 0 5 10 15 20; do for S in 1 2; do J+=("$L $S"); done; done
i=0
while [ $i -lt ${#J[@]} ]; do
  for k in 0 1; do
    [ $((i + k)) -lt ${#J[@]} ] || continue
    set -- ${J[$((i + k))]}
    [ -f rt_runs/m36b_6997/subon_w34_l$1_s$2/sub.npz ] || run subon m36b_6997 34 $1 $2 &
  done
  wait; i=$((i + 2))
done
echo TS_RUNS_DONE
