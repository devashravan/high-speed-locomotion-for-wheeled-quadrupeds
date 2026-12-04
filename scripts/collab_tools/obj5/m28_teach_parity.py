"""Parity: _w8_teach in the patched joint_bc (per-row W) vs wteach.py's TorchScript (constant W) on m22, all modes."""
import os, re, sys
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from wteach import WTeach

src = open(os.path.join(H, "m28src", "joint_bc.py"), encoding="utf-8").read()
fn = src[src.index("def _w8_teach("):src.index("# ===== Objective D2 TrackBC")]
ns = {"torch": torch, "ONE_STEP_WIDTH": 60}
exec(fn, ns)
m22 = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu")
torch.manual_seed(1)
x = torch.randn(300, 360) * 0.3
for f in range(6):                                     # realistic wheel speeds 0-38 rad/s
    for j in (3, 7, 11, 15):
        x[:, 25 * 6 + 16 * f + j] = torch.linspace(0.0, 38.0, 300) / 20.0
with torch.no_grad():
    for W in (26.0, 30.0, 34.0):
        for mode, k in ((0, 0.0), (1, 0.0), (2, 0.0), (2, 0.94), (3, 0.94)):
            a = ns["_w8_teach"](m22, x, torch.full((300,), W), mode, 0.8, 0.95, k)
            b = WTeach(m22, W, mode, 0.8, 0.95, k)(x)
            print(f"W {W} mode {mode} k {k}: max |diff| {float((a - b).abs().max()):.2e}")
