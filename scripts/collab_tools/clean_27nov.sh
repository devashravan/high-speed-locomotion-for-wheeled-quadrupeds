#!/usr/bin/env bash
# 27 Nov ~03:45, the team lead "delete unnecessary files from mars": remove raw per-run test folders (time series) in
# ~/claude_stab/speed only. Result tables (speed/*.txt) stay; battery summary.md / csv and joint summaries are copied to
# speed/summaries/ first. Kept: every checkpoint, every package in ckpt/, every training run folder, s0_sweep, stops,
# yaw_cand, ys3_w0, um_push, and the battery folders of the references (ys3_620_c60, a1e_919_c70).
set -u
cd $HOME/claude_stab/speed
mkdir -p summaries
echo "before: $(df -h / | tail -1)"
for d in deva_sweep/y4i_* deva_sweep/y4j_* deva_sweep/y4k_* deva_sweep/y4l_* deva_sweep/f8b30c65_* deva_sweep/ys3g40_* \
         deva_sweep/ys3_630_* deva_sweep/ys3c65_* deva_sweep/a1d_820_* deva_sweep/sgate_y4* deva_sweep/sgate_f8b30c65* \
         deva_sweep/sgate_ys3c65* deva_sweep/sgate_a1d_820* deva_sweep/sgate_umang* deva_sweep/sgate_teacher_arpit* \
         deva_sweep/umang* deva_sweep/teacher_arpit*; do
  [ -d "$d" ] || continue
  b=$(basename $d)
  for f in summary.md summary.csv; do [ -f $d/$f ] && cp $d/$f summaries/${b}_$f; done
  rm -rf "$d"
done
for d in hs_measured/tqf_* hs_measured/tqwa_* hs_measured/rtpd* hs_measured/r3d0b_*; do
  [ -d "$d" ] || continue
  b=$(basename $d)
  [ -f $d/joint_stats/summary.csv ] && cp $d/joint_stats/summary.csv summaries/hs_${b}_summary.csv
  rm -rf "$d"
done
rm -f hs_measured/tqf_*.log hs_measured/tqwa_*.log hs_measured/rtpd*.log hs_measured/r3d0b_*.log
rm -rf a1_stops a1_s0 y4i_stops y4i_s0 y4j_stops y4j_s0 y4k_stops y4k_s0 y4l_stops y4l_s0 um_stops tt_stops_arpit_c6 ar_caps
echo "after:  $(df -h / | tail -1)"
du -sm . | tail -1
ls summaries | wc -l
ls *.txt | wc -l
