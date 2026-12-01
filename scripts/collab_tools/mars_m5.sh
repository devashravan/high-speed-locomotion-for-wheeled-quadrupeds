#!/usr/bin/env bash
# Local (30 Nov): run m5 = copy the REAR-THIGH PHASE LEAD teacher into m3 @2380 on Mars's GPU (tmux claude_tr).
# NOT started without the team lead's go. Teacher = m3 @2380 wrapped with pwrap "ld=0.2,ldm=rt" (36 seeds, flipped law:
# peak 6.358 / 6.117, held 6.233, 100 m 17.73 s, wheel distance 287.6 / 190.1 mm, 0 of 36 delayed contacts; m3 itself
# 6.199 / 6.060, 6.092, 18.02 s, 282.6 / 170.0, 2 of 36). Recipe = run m3 (labels on every row commanded above 5,
# lambda 1000, LR 2e-5, 10 critic-only + 300 updates, flipped braking on 75 % of envs, self-contact ends the episode on
# every tile), with ONE change: rows commanded 5 or less are held to the start checkpoint m3 @2380 (not p2 @2160).
# Usage: mars_m5.sh smoke|go ["<pwrap spec>"] [run name]
cd "D:/inter iit/collab/tools"
MODE=${1:-smoke}; SPEC=${2:-ld=0.2,ldm=rt}; RN=${3:-m5}
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars_mkt.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && cp tools/mars_mkt.sh tools/mkt.sh && rm -rf ckpt/pkg_ps_t$RN && bash tools/mkt.sh t$RN pkg_m3_2380_c70 '$SPEC' | tail -1 && cat ckpt/pkg_ps_t$RN/spec.txt && md5sum ckpt/pkg_ps_t$RN/model_jit.pt | cut -c1-32 && ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m3/model_2380.pt | head -2" || exit 1
cat > RUN_ENV <<EOT
export XT_S3_RUN=$RN XT_S3_TEACHER=t$RN XT_S3_INIT_RUN=m3 XT_S3_INIT_CK=2380 XT_S3_ANCHOR_INIT=1
export XT_S3_FLAT=0 XT_S3_PW=1 XT_S3_LAUNCH_W=-1 XT_S3_RAMP=1 XT_S3_MIRROR=${XT_M5_MIRROR:-0.75} XT_S3_TERM_ALL=1
export XT_S3_SHAKE_L=5 XT_S3_ITERS=${XT_M5_ITERS:-310}
EOT
bash mars_m4.sh $MODE
