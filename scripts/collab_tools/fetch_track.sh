#!/usr/bin/env bash
# Local: package the submission candidate = p2 @2160 with the command correction inside the policy file (Mars
# ckpt/pkg_ps_cm2) into the repo's runs/p2_2160_track_c70 with its README, and zip it.
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
R="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
D="$R/p2_2160_track_c70"
mkdir -p "$D"
scp -q $K "mars@10.61.0.192:claude_stab/ckpt/pkg_ps_cm2/model_jit.pt" "$D/model_2160_track_jit.pt" || exit 1
bash mars_cmd.sh 'cd claude_stab/ckpt; sha256sum pkg_ps_cm2/model_jit.pt pkg_p2_2160_c70/model_jit.pt | cut -c1-16,65-; cat pkg_ps_cm2/spec.txt 2>/dev/null | head -3'
cp "$R/p2_2160_c70/model_2160_jit.pt" "$D/model_2160_plain_jit.pt"
cp "$R/p2_2160_c70/model_2160.pt" "$D/model_2160.pt"
cp pwrap.py "$D/pwrap.py"
cp readme_p2_2160_track.txt "$D/README.txt"
cd "$R"
rm -f p2_2160_track_c70.zip
python -m zipfile -c p2_2160_track_c70.zip p2_2160_track_c70
python -m zipfile -l p2_2160_track_c70.zip
ls -la p2_2160_track_c70.zip
