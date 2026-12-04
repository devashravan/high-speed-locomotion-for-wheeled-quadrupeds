#!/usr/bin/env bash
# Laptop: print the gear-3 CMA progress every 4.5 min (latest gen line of each chain-1 log) until the chain exits.
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
while true; do
  out=$(ssh -T -i "$K" $M "cd ~/claude_stab/obj5/g3 && for f in c1_*.log; do echo \"\$f: \$(grep -c '^gen' \$f) gens | \$(grep '^gen' \$f | sort -t' ' -k6 -g | tail -0) \$(grep '^gen' \$f | awk '{print \$6}' | sort -g | tail -1) best-so-far | last: \$(tail -1 \$f | cut -c1-230)\"; done; tail -2 chain1.log")
  echo "== $(date +%H:%M)"; echo "$out"
  echo "$out" | grep -q G3_CHAIN1_EXIT && break
  sleep 270
done
echo G3_WATCH_END
