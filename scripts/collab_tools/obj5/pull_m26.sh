#!/bin/bash
# Pull m26 (final @6050 + @5900) from Mars into runs/m26_6050 for a zip package.
set -e
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/m26_6050"
O="/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"
M="mars@10.61.0.192"
L="claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_01-53-36_m26"
mkdir -p "$D/params" "$D/alt_5900"
scp -q -i "$K" "$M:$L/model_6050.pt" "$D/"
scp -q -i "$K" "$M:$L/model_6050_jit.pt" "$D/"
scp -q -i "$K" "$M:$L/params/agent.yaml" "$D/params/"
scp -q -i "$K" "$M:$L/params/env.yaml" "$D/params/"
scp -q -i "$K" "$M:$L/model_5900_jit.pt" "$D/alt_5900/"
cp "$O/pk/m26/deploy.yaml" "$D/deploy.yaml"
cp "$O/pk/m26/deploy.yaml" "$D/params/deploy.yaml"
for f in patch_m24.py patch_m26.py m26_setup.sh patch_wheel_w.py gsat.py; do
  [ -f "$O/$f" ] && cp "$O/$f" "$D/params/"
done
md5sum "$D/model_6050_jit.pt" "$D/alt_5900/model_5900_jit.pt"
ls -la "$D" "$D/params"
