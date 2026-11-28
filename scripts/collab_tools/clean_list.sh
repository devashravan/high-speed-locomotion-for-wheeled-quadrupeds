#!/usr/bin/env bash
# List the raw folders made on 26-27 Nov evening / night (candidates for deletion) with sizes.
cd $HOME/claude_stab/speed
df -h ~ | tail -1
echo "--- tonight's test folders"
du -sh y4a_s0 y4a_stops y4b_s0 y4b_stops y4c_s0 y4c_stops y4d_s0 y4d_stops y4e_s0 y4e_stops y4e_ja y4f_s0 y4f_stops \
  y4g_s0 y4g_stops y4h_s0 y4h_stops ds_m05_k03 ds_m05_k01 ds_m05_k00 ds_m10_k01 don_s0 don_stops don_ja ga_s0 \
  stops yaw_cand ys3_w0 ys3_w0_ja 2>/dev/null
echo "--- battery folders (deva_sweep), newest first"
ls -dt deva_sweep/*/ | head -16 | xargs du -sh
du -sh deva_sweep
echo "--- eval plots (hs_measured) made tonight"
du -sh hs_measured 2>/dev/null; ls -d hs_measured/y4* hs_measured/w0_* 2>/dev/null | wc -l
echo "--- other big items in speed/"
du -sh */ 2>/dev/null | sort -h | tail -12
echo "--- wrapper packages in ckpt (pkg_y4_*)"
du -shc $HOME/claude_stab/ckpt/pkg_y4_* 2>/dev/null | tail -1; ls -d $HOME/claude_stab/ckpt/pkg_y4_* | wc -l
