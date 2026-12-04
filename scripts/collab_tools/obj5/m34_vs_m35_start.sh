#!/usr/bin/env bash
# Laptop: first ~15 iterations of m34 vs m35 on the same stats (are c1 / b1 / curriculum levels new?).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" $M 'cd claude_stab/m16p; for r in m34 m35; do tr "\r" "\n" < $r.log > /tmp/$r.txt; echo "== $r"
for k in "c1_calf_hip:" "b1_contact:" "Episode_Termination/time_out" "terrain_levels" "d2_frac_pteach" "e_flat_frac" "m35_mild_share" "m35_slope_share" "d2_frac_m35_mild"; do
  echo "$k $(grep -a "$k" /tmp/$r.txt | head -16 | awk "{printf \" %s\", \$NF}")"
done; done
grep -a "level\|Curriculum" /tmp/m35.txt | head -30 | sed "s/  */ /g" | sort -u | head -30'
