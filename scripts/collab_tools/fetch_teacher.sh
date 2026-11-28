#!/usr/bin/env bash
# Local: copy the posture TEACHER (wrapper jit of e6, Mars ckpt/pkg_ps_<name>) into the repo's runs/ folder for the
# laptop viewer, with e6's deploy params. Usage: fetch_teacher.sh [name=em3w]   -> runs/t_<name>_c70/model_jit.pt
N=${1:-em3w}
REPO="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
D="$REPO/runs/t_${N}_c70"
mkdir -p "$D" && rm -rf "$D/params" && cp -r "$REPO/runs/e6_2000_c70/params" "$D/" || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes "mars@10.61.0.192:claude_stab/ckpt/pkg_ps_$N/model_jit.pt" "$D/model_jit.pt" || exit 1
ls -la "$D" | awk '{print $5, $NF}'
