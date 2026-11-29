#!/usr/bin/env bash
# Local: copy checkpoints of a stage 3 run from ub to Mars (relay over the laptop) so that every screen runs on Mars'
# evaluator like all earlier numbers. Usage: ub_s3_fetch.sh <run> <ckpt> [<ckpt> ...]
# ub: tar <run dir>/model_<ckpt>.pt + _jit.pt + params (read-only there). Mars: untar under the same logs path.
# A copy of each tar stays in collab/runs_ub/ on the laptop.
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
UB=narmety_vamshi@10.13.1.162; UH=/home2/home/narmety_vamshi/soumil_claude
RN=${1:?run}; shift; CK="$*"; [ -n "$CK" ] || { echo "no checkpoints"; exit 1; }
T=claude_${RN}_$(echo $CK | tr ' ' '_').tgz
bash ub_cmd.sh "cd \$HOME/claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1); F=\"\$R/params\"; for M in $CK; do [ -f \$R/model_\${M}_jit.pt ] || { echo \"missing \$M\"; exit 1; }; F=\"\$F \$R/model_\$M.pt \$R/model_\${M}_jit.pt\"; done; tar czf $T \$F && du -m $T" || exit 1
mkdir -p ../runs_ub
scp -q $K $UB:$UH/claude_stab/$T ../runs_ub/$T || { echo "fetch from ub failed"; exit 1; }
bash ub_cmd.sh "rm -f \$HOME/claude_stab/$T"
scp -q $K ../runs_ub/$T mars@10.61.0.192:claude_stab/$T || { echo "copy to Mars failed"; exit 1; }
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && tar xzf $T && rm -f $T && ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tr '\n' ' ' && df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
echo UB_S3_FETCH_DONE
