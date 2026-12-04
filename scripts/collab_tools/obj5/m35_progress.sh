#!/usr/bin/env bash
# Laptop: m35 training progress on Mars (iteration, key stats, checkpoints, disk).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" $M 'cd claude_stab/m16p; date +%H:%M; L=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m35 2>/dev/null | tail -1); echo "$L"; ls $L 2>/dev/null | grep model_ | tr "\n" " "; echo
tr "\r" "\n" < m35.log > /tmp/m35p.txt
grep -a "Learning iteration" /tmp/m35p.txt | tail -1
for k in "Mean reward:" "Mean episode length:" "d2_frac_pteach" "d2_rmse_pteach_legs" "d2_rmse_m35_mild_legs" "d2_rmse_m35_climb_legs" "d2_frac_m35_mild" "d2_frac_m35_climb" "m35_w9_climb_clip_frac" "c1_calf_hip:" "b1_contact:" "m31_gap:" "w9_on_frac" "m34_fext_over_share" "Traceback" "TRAIN_EXIT"; do
  echo "$k $(grep -a "$k" /tmp/m35p.txt | tail -6 | awk "{printf \" %s\", \$NF}")"
done
df -Pm / | tail -1'
