#!/usr/bin/env bash
# Copy YS3 at cap 7.0 from Mars, check which checkpoint it is and how its deploy.yaml differs from the local c60 one.
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
R="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
ssh $K mars@10.61.0.192 "md5sum claude_stab/ckpt/pkg_ys3_c70/model_jit.pt claude_stab/ckpt/pkg_ys3_620_c60/model_620_jit.pt"
scp -r $K mars@10.61.0.192:claude_stab/ckpt/pkg_ys3_c70 "$R/ys3_620_c70"
ls -R "$R/ys3_620_c70"
diff "$R/ys3_620_c60/params/deploy.yaml" "$R/ys3_620_c70/params/deploy.yaml"
diff "$R/ys3_620_c60/params/deploy.yaml" "$R/ys3_620_c65/params/deploy.yaml"
