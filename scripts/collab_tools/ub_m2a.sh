#!/usr/bin/env bash
# Local (30 Nov): launch run m2a on ub through Slurm (ONE job). Settings: tools/slurm_payload.sh (defaults = m2a).
# Usage: ub_m2a.sh smoke   -> the job runs only the 13-update smoke test and prints the m2a checks
#        ub_m2a.sh go      -> smoke test, then the real run if the smoke exits 0
# Step 1: syntax checks of everything that is pasted into the GPU tree. Step 2: build the teacher on Mars:
# ckpt/pkg_ps_tm2a = m1 @2460 with the launch correction (front-support pitch feedback, gain 2, fading out as the
# mean wheel speed goes 5 -> 10 rad/s). Step 3: ub_s3b.sh copies it and the tools to ub and submits.
cd "D:/inter iit/collab/tools"
MODE=${1:-smoke}
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
SPEC=${XT_M2A_SPEC:-gate=5:6,dead=0.0175,emax=0.06,kpf=2,wo=5:10}
bash -n slurm_payload.sh && bash -n d5_go.sh || exit 1
python check_objd2.py || exit 1
python -c "import ast; ast.parse(open('pwrap.py',encoding='utf-8').read()); print('pwrap parses')" || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && rm -rf ckpt/pkg_ps_tm2a && bash tools/mkt.sh tm2a pkg_m1_2460_c70 '$SPEC' | tail -1 && cat ckpt/pkg_ps_tm2a/spec.txt && md5sum ckpt/pkg_ps_tm2a/model_jit.pt | cut -c1-32" || exit 1
XT_S3_MODE=$MODE XT_S3_TEACHER=tm2a XT_S3_SPEC=prebuilt bash ub_s3b.sh
