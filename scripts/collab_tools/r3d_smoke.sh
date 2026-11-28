#!/usr/bin/env bash
# R3D smoke (26 Nov): frame round-trip check, Robust3 jit on GPU, then 4 updates on 1024 envs.
cd $HOME/claude_stab
PYTHONPATH=$PWD ~/venvs/dhav/bin/python - <<'EOF'
import torch
from xterra_loco.mjlab.rl.relabel_bc import R3SprintBCPPO as C
a = torch.randn(3, 360)
f = C._frames(a, 6)
assert torch.equal(C._flat(f), a), "round trip"
assert torch.equal(f[:, -1, 0:3], a[:, 15:18]) and torch.equal(f[:, -1, 9:25], a[:, 134:150]), "newest frame cols"
j = torch.jit.load("ckpt/pkg_robust3/model_1000_jit.pt", map_location="cuda")
x = C._flat(torch.cat([f[:, :1].expand(3, 6, 60), f], 1)).cuda()
print("frames ok; r3 out", tuple(j(x).shape))
EOF
timeout 900 bash tools/r3d_run.sh 4 1024 r3dsmoke
grep -m3 -A16 "Traceback" r3dsmoke.log | head -40
grep -E "r3_|Learning iteration|action std" r3dsmoke.log | tail -24
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_r3dsmoke
