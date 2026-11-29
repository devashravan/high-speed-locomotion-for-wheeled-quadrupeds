#!/usr/bin/env bash
# 27 Nov, the team lead "Yes, delete them": remove the raw run folders made on the 26-27 Nov evening / night. Summary tables
# (speed/*.txt) stay; per-battery summary.md / csv and per-eval joint_stats/summary.csv are copied to speed/summaries/
# first. Kept: stops, yaw_cand, ys3_w0, ys3_w0_ja, s0_sweep, every older folder, all packages in ckpt/.
set -u
cd $HOME/claude_stab/speed
mkdir -p summaries
echo "before: $(df -h ~ | tail -1)"
for d in deva_sweep/tqwa750_c* deva_sweep/tqf769_c* deva_sweep/a3c8g_* deva_sweep/a3c10g_* deva_sweep/ys3c70_* \
         deva_sweep/sgate_tqwa750_c* deva_sweep/sgate_tqf769_c* deva_sweep/sgate_a3c8g_* deva_sweep/sgate_a3c10g_* \
         deva_sweep/sgate_ys3c70_*; do
  [ -d "$d" ] || continue
  b=$(basename $d)
  for f in summary.md summary.csv; do [ -f $d/$f ] && cp $d/$f summaries/${b}_$f; done
  rm -rf "$d"
done
for d in hs_measured/y4a_* hs_measured/y4b_* hs_measured/w0_ys3c70*; do
  [ -d "$d" ] || continue
  b=$(basename $d)
  [ -f $d/joint_stats/summary.csv ] && cp $d/joint_stats/summary.csv summaries/hs_${b}_summary.csv
  rm -rf "$d"
done
rm -f hs_measured/y4a_*.log hs_measured/y4b_*.log hs_measured/w0_ys3c70*.log
rm -rf y4a_s0 y4a_stops y4b_s0 y4b_stops y4c_s0 y4c_stops y4d_s0 y4d_stops y4e_s0 y4e_stops y4e_ja y4f_s0 y4f_stops \
       y4g_s0 y4g_stops y4h_s0 y4h_stops ds_m05_k03 ds_m05_k01 ds_m05_k00 ds_m10_k01 don_s0 don_stops don_ja ga_s0
echo "after:  $(df -h ~ | tail -1)"
ls summaries | wc -l
ls *.txt | wc -l
