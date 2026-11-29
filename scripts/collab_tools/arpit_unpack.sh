#!/usr/bin/env bash
# Inspect teammate B's model, copy it into runs/arpit_8800 and to Mars as ckpt/pkg_arpit_8800.
S="C:/Users/acer/Desktop/arpit_eval"
R="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/arpit_8800"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
unzip -l "$S/model_8800_jit.pt.zip" | head -8
mkdir -p "$R/params"
cp "$S/agent.yaml" "$S/deploy.yaml" "$S/env.yaml" "$R/params/"
# a TorchScript archive is itself a zip: if the listing shows .../data.pkl it IS the jit file
if unzip -l "$S/model_8800_jit.pt.zip" | grep -q "data.pkl"; then cp "$S/model_8800_jit.pt.zip" "$R/model_jit.pt"; else (cd "$R" && unzip -o -q "$S/model_8800_jit.pt.zip" && mv model_8800_jit.pt model_jit.pt); fi
ls -la "$R"
echo "--- deploy.yaml diff (teammate B <  > ys3_620_c70)"
diff "$R/params/deploy.yaml" "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/ys3_620_c70/params/deploy.yaml"
echo "--- agent.yaml (head)"
grep -n -E "experiment_name|run_name|class_name|history|hidden_dims|max_iterations" "$R/params/agent.yaml"
ssh $K mars@10.61.0.192 "mkdir -p claude_stab/ckpt/pkg_arpit_8800"
scp $K "$R/model_jit.pt" mars@10.61.0.192:claude_stab/ckpt/pkg_arpit_8800/model_jit.pt
scp -r $K "$R/params" mars@10.61.0.192:claude_stab/ckpt/pkg_arpit_8800/
ssh $K mars@10.61.0.192 "ls -la claude_stab/ckpt/pkg_arpit_8800"
