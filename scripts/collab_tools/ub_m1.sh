#!/usr/bin/env bash
# Local (29 Nov): launch run m1 on ub through Slurm (ONE job). Settings are in tools/slurm_payload.sh (defaults = m1).
# Step 1: make the teacher a package on Mars: ckpt/pkg_ps_tmz1 = the hand-over wrapper mz_1 (p2 @2160 + command-gated
#         tqwa @750 with hips out 0.03) + p2's deploy params. Step 2: ub_s3b.sh copies it to ub and submits.
cd "D:/inter iit/collab/tools"
TN=${XT_S3_TEACHER:-tmz1}; SRC=${XT_M1_SRC:-2026-11-29_soup_mz/model_1_jit.pt}
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && P=ckpt/pkg_ps_$TN && mkdir -p \$P && cp logs/him_rsl_rl/mjlab/dhav1w/highspeed/$SRC \$P/model_jit.pt && rm -rf \$P/params && cp -r ckpt/pkg_p2_2160_c70/params \$P/ && echo 'mixwrap p2_2160 + tqwa_750(gate=5:6,fh=0.03,rh=0.03), gate=5:6,st=0.2:0.6 [$SRC]' > \$P/spec.txt && md5sum \$P/model_jit.pt | cut -c1-32 && ls \$P | tr '\n' ' '" || exit 1
XT_S3_TEACHER=$TN XT_S3_SPEC=prebuilt bash ub_s3b.sh
