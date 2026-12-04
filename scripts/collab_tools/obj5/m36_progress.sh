#!/usr/bin/env bash
# Laptop: m36 training progress on Mars (iteration, release exposure with the RESTORED curriculum, copy errors, safety).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" $M 'cd claude_stab/m16p; date +%H:%M; L=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m36 2>/dev/null | tail -1); ls $L 2>/dev/null | grep model_ | tr "\n" " "; echo
tr "\r" "\n" < m36.log > /tmp/m36p.txt
grep -a "Learning iteration" /tmp/m36p.txt | tail -1
grep -a "restored terrain" /tmp/m36p.txt | head -1
for k in "m36_rel_share" "m35_mild_share" "d2_frac_m36_rough" "d2_rmse_m36_rough_legs" "d2_frac_m35_mild" "d2_rmse_m35_mild_legs" "d2_frac_pteach" "d2_frac_m35_climb" "e_flat_frac" "c1_calf_hip:" "b1_contact:" "m31_gap:" "m34_fext_over_share" "Traceback" "TRAIN_EXIT"; do
  echo "$k $(grep -a "$k" /tmp/m36p.txt | tail -8 | awk "{printf \" %s\", \$NF}")"
done
df -Pm / | tail -1'
