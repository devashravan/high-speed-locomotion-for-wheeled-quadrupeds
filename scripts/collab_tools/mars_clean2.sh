#!/usr/bin/env bash
# Local: Mars disk is at the 600 MB floor again. Delete PACKAGE COPIES of today's dropped wrappers / blends / unselected
# checkpoints (each is a copy of a file that stays in its run folder under logs/, or a wrapper that tools/mixwrap.py /
# mkt.sh rebuild in seconds). Kept: every m1 / m2a package, s3d 2270 + 2310, s3b 2260, s3c 2260, s3a 2240, tqwa / tqf /
# rtpd / r3d0b, p2, the teachers tmz1 / tm2a / tc7 / tb5 / trc2. Nothing outside ~/claude_stab/ckpt and speed/ traces.
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/ckpt && rm -rf pkg_mq_*_c70 pkg_mp_*_c70 pkg_mz_[2-6]_c70 pkg_my_[1-2]_c70 pkg_my_[4-6]_c70 pkg_mx_*_c70 pkg_s3t_*_c70 pkg_s3v_*_c70 pkg_ps_tl[2-6a-g] pkg_ps_k[2-6] pkg_ps_base pkg_ps_[a-k] && for M in 2280 2290 2300 2320 2330 2340 2350 2360 2369; do [ -f ../logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s3d/model_${M}_jit.pt ] && rm -rf pkg_s3d_${M}_c70; done; for M in 2220 2250 2280 2310 2370 2400 2430 2469; do [ -f ../logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m1/model_${M}_jit.pt ] && rm -rf pkg_m1_${M}_c70; done; cd ..; find speed -name timeseries.npz -delete; ls -d ckpt/pkg_m1_* ckpt/pkg_m2a_* ckpt/pkg_s3d_* | tr "\n" " "; echo; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
