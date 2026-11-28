#!/usr/bin/env bash
# Local: fetch p3 @2319 from Mars (package jit + training checkpoint) into the repo's runs/ and zip it with its README.
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
D="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/p3_2319_c70"
mkdir -p "$D"
R=$(bash mars_cmd.sh 'ls -d $HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p3 | tail -1' | tr -d '\r')
[ -n "$R" ] || { echo "run dir not found"; exit 1; }
bash mars_cmd.sh 'ls -la claude_stab/ckpt/pkg_p3_2319_c70/'
scp -q $K "mars@10.61.0.192:$R/model_2319.pt" "$D/model_2319.pt" || exit 1
scp -q $K "mars@10.61.0.192:claude_stab/ckpt/pkg_p3_2319_c70/model_jit.pt" "$D/model_2319_jit.pt" || exit 1
cp readme_p3_2319.txt "$D/README.txt"
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
rm -f p3_2319_c70.zip
python -m zipfile -c p3_2319_c70.zip p3_2319_c70
python -m zipfile -l p3_2319_c70.zip
ls -la p3_2319_c70.zip
