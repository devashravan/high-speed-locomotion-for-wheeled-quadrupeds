#!/usr/bin/env bash
# Local: build runs/s3d_2270 (same layout as runs/all_obj) from the checkpoint tar fetched from ub, and compare its
# files with what was screened on Mars. Does NOT zip (the README is written afterwards).
set -u
REPO="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
cd "/d/inter iit/collab/runs_ub" || exit 1
T=$(ls -t claude_s3d_*.tgz | head -1); echo "tar: $T ($(du -m "$T" | cut -f1) MB)"
X=/tmp/claude_s3d_x; rm -rf $X; mkdir -p $X
tar xzf "$T" -C $X || exit 1
J=$(find $X -name model_2270_jit.pt | head -1); R=$(dirname "$J"); echo "run dir in tar: ${R#$X/}"
D="$REPO/runs/s3d_2270"; mkdir -p "$D/params"
cp "$R/model_2270.pt" "$R/model_2270_jit.pt" "$D/" || exit 1
cp "$R/params/deploy.yaml" "$R/params/agent.yaml" "$R/params/env.yaml" "$D/params/" || exit 1
rm -rf $X
ls -la "$D" "$D/params" | cut -c24-120
echo "--- deploy.yaml of the s3d run vs runs/all_obj (the shipped p2 package):"
cmp "$D/params/deploy.yaml" "$REPO/runs/all_obj/params/deploy.yaml" && echo "deploy.yaml IDENTICAL to all_obj"
diff "$D/params/deploy.yaml" "$REPO/runs/all_obj/params/deploy.yaml" | head -20
echo "--- md5 here:"
md5sum "$D/model_2270_jit.pt" "$D/model_2270.pt" | sed 's#/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/##'
echo "--- md5 of the file that was screened on Mars (pkg_s3d_2270_c70) and its deploy.yaml vs this one:"
cd "/d/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/ckpt/pkg_s3d_2270_c70 && md5sum model_jit.pt params/deploy.yaml'
md5sum "$D/params/deploy.yaml" "$REPO/runs/all_obj/params/deploy.yaml" | cut -c1-34
echo "--- load test:"
python -c "
import torch, sys
m = torch.jit.load(r'D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/s3d_2270/model_2270_jit.pt', map_location='cpu').eval()
p = torch.jit.load(r'D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/all_obj/model_2160_jit.pt', map_location='cpu').eval()
torch.manual_seed(0); x = torch.randn(64, 360) * 0.5
with torch.no_grad(): a, b = m(x), p(x)
print('s3d output', tuple(a.shape), 'finite', bool(torch.isfinite(a).all()), '| rms difference to p2 @2160 on random observations', round(float((a - b).pow(2).mean().sqrt()), 4))
" 2>&1 | tail -2
echo BUILD_DONE
