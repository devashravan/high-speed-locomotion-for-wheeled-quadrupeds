#!/usr/bin/env bash
# Keep model_N with N % 25 == 20 plus the newest 2 in my w1c run dir; stops when w1c exits.
cd $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed
while [ ! -f $HOME/claude_stab/STOP_w1c_prune ]; do
  for d in *_w1c; do
    [ -d "$d" ] || continue
    ns=$(ls $d | sed -n "s/^model_\([0-9]*\)\.pt$/\1/p" | sort -n); last2=$(echo "$ns" | tail -2)
    for n in $ns; do
      echo "$last2" | grep -qx $n && continue
      [ $((n % 25)) -ne 20 ] && rm -f $d/model_${n}.pt $d/model_${n}_jit.pt
    done
  done
  grep -q "w1c exit" $HOME/claude_stab/w1c.log 2>/dev/null && break
  sleep 30
done
