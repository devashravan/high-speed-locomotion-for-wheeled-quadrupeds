#!/usr/bin/env bash
# Training-curve summary from a stage log (Mars): value of each metric at iterations 1, 25, 50, ... and the last.
# Usage: bash trend.sh <log> [metric ...]
L=$1; shift
M=${@:-"Mean reward Mean episode length mean value_function loss mean surrogate loss mean entropy loss mean bc loss Mean action noise std terrain_levels/mean terrain_levels/fall_frac/flat terrain_levels/fall_frac/obstacles terrain_levels/fall_frac/random_rough terrain_levels/fall_frac/d2_slope terrain_levels/row_mean/d2_slope d2_slope_stats/slope_vx d2_slope_stats/slope_head_err_deg d2_slope_stats/slope_incline twist/error_vel_xy twist/error_vel_yaw time_out base_contact bad_orientation self_collision"}
n=$(grep -a -c "Iteration time" "$L")
echo "iterations: $n"
IFS='|'
for k in $(echo "$M" | sed 's/ \(Mean \|mean \|terrain\|d2_\|twist\|time_out\|base_\|bad_\|self_\)/|\1/g'); do
  v=$(grep -a " ${k}:" "$L" | awk -F: '{print $NF}' | awk '{print $1}')
  [ -z "$v" ] && continue
  echo "$v" | awk -v name="$k" 'BEGIN{n=0} {a[++n]=$1} END{printf "%-42s", name; for(i=1;i<=n;i++) if(i==1||i%25==0||i==n) printf " %9.4g", a[i]; printf "   (n=%d)\n", n}'
done
