#!/usr/bin/env bash
# Copy the b1d_1076 package (cap 7.0) from Mars into the repo's runs/ folder, same layout as runs/ys3_630_c60.
D="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/b1d_1076_c70"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mkdir -p "$D"
scp -q $K mars@10.61.0.192:claude_stab/ckpt/pkg_b1d_1076_c70/model_jit.pt "$D/model_1076_jit.pt" || exit 1
scp -q -r $K mars@10.61.0.192:claude_stab/ckpt/pkg_b1d_1076_c70/params "$D/" || exit 1
cd "D:/inter iit/collab/tools"
PT=$(bash mars_cmd.sh 'ls -d claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d | tail -1')/model_1076.pt
scp -q $K mars@10.61.0.192:$PT "$D/model_1076.pt" || exit 1
bash mars_cmd.sh 'cd claude_stab; md5sum ckpt/pkg_b1d_1076_c70/model_jit.pt logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d/model_1076.pt; md5sum logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_b1d/model_1076_jit.pt'
md5sum "$D/model_1076_jit.pt" "$D/model_1076.pt"
ls -la "$D" "$D/params"
grep -n -A6 "^twist_command" "$D/params/deploy.yaml"
