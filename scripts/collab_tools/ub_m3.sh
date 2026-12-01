#!/usr/bin/env bash
# Local (30 Nov): launch a DISTILLATION run on ub through Slurm (ONE job): copy a stateless wrapper teacher of
# s3d @2270 (tools/pwrap.py, e.g. the shake -> slower command teacher "cq=4:4") into the network, on every row
# commanded above 5 m/s (flat, rough, loaded, turning, after a push), with the flipped braking law on 75 % of envs
# and self-contact termination on every tile. Recipe = run m1 (copy 0.995 in 300 updates): lambda 1000, LR 2e-5,
# 10 critic-only + 300 updates, labels at full strength from the first actor update, p2 @2160 held at or below 5.
# Usage: ub_m3.sh smoke|go "<pwrap spec>" [run name] [shake L for the diagnostics] [base package] [init run] [init ckpt]
cd "D:/inter iit/collab/tools"
MODE=${1:-smoke}; SPEC=${2:?pwrap spec}; RN=${3:-m3}; SL=${4:-4}; BASE=${5:-pkg_s3d_2270_c70}; IR=${6:-s3d}; IC=${7:-2270}
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
UB=narmety_vamshi@10.13.1.162; UH=/home2/home/narmety_vamshi/soumil_claude
bash -n slurm_payload.sh && bash -n d5_go.sh || exit 1
python check_objd2.py || exit 1
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && rm -rf ckpt/pkg_ps_t$RN && bash tools/mkt.sh t$RN $BASE '$SPEC' | tail -1 && cat ckpt/pkg_ps_t$RN/spec.txt && md5sum ckpt/pkg_ps_t$RN/model_jit.pt | cut -c1-32" || exit 1
cat > RUN_ENV <<EOF
export XT_S3_RUN=$RN XT_S3_TEACHER=t$RN XT_S3_INIT_RUN=$IR XT_S3_INIT_CK=$IC
export XT_S3_FLAT=0 XT_S3_PW=1 XT_S3_LAUNCH_W=-1 XT_S3_RAMP=1 XT_S3_MIRROR=${XT_M3_MIRROR:-0.75} XT_S3_TERM_ALL=1
export XT_S3_SHAKE_L=$SL XT_S3_ITERS=${XT_M3_ITERS:-310}
EOF
cat RUN_ENV
scp -q $K RUN_ENV $UB:$UH/claude_stab/RUN_ENV || { echo "RUN_ENV push failed"; exit 1; }
XT_S3_MODE=$MODE XT_S3_TEACHER=t$RN XT_S3_SPEC=prebuilt bash ub_s3b.sh
