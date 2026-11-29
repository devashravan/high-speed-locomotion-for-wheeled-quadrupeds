#!/usr/bin/env bash
# Local: Mars disk is at the 600 MB floor. Delete PACKAGE COPIES of today's non-selected s3b / s3c checkpoints
# (ckpt/pkg_<run>_<M>_c70 = copy made by e_screen.sh; every model stays in the run folder on Mars, on ub and in
# collab/runs_ub/*.tgz on the laptop). Kept: s3b 2190 2230 2240 2260, s3c 2260. Nothing else is touched.
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/ckpt && du -sm pkg_s3b_2180_c70 | cut -f1 && for M in 2180 2200 2210 2220 2250 2269; do [ -f ../logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s3b/model_${M}_jit.pt ] && rm -rf pkg_s3b_${M}_c70; done; for M in 2180 2190 2200 2210 2220 2230 2240 2250 2269; do [ -f ../logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s3c/model_${M}_jit.pt ] && rm -rf pkg_s3c_${M}_c70; done; ls -d pkg_s3b_* pkg_s3c_* | tr "\n" " "; echo; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; du -sm ../speed ../logs 2>/dev/null | tr "\n" " "'
