"""Unit checks for wteach.py: with W = 40 every mode equals m22; T1 below the ramp equals m22; T2 at f = 1 equals T1."""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wteach import WTeach

m22 = torch.jit.load(r"D:\inter iit\collab\obj5\pk\id\final.pt", map_location="cpu")
torch.manual_seed(0)
x = torch.randn(256, 360) * 0.3
with torch.no_grad():
    ref = m22(x)
    for mode in (0, 1, 2, 3):
        k = 1.5 if mode == 3 else 0.0                       # T3 with a loose cap = no cap
        t = WTeach(m22, 40.0, mode, 0.8, 0.95, k)
        print(f"W 40 mode {mode}: max |diff| vs m22 {float((t(x) - ref).abs().max()):.2e}")
    xl = x.clone()                                          # all wheel speeds small (|w| < 0.8 W): T1 = m22
    h = 6
    for f in range(h):
        for j in (3, 7, 11, 15):
            xl[:, 25 * h + 16 * f + j] = 0.5 * torch.rand(256)          # <= 10 rad/s
    print(f"W 30 mode 1, slow wheels: max |diff| vs m22 {float((WTeach(m22, 30.0, 1, 0.8, 0.95, 0.0)(xl) - m22(xl)).abs().max()):.2e}")
    print(f"W 30 mode 2 vs mode 1, slow wheels: max |diff| {float((WTeach(m22, 30.0, 2, 0.8, 0.95, 0.0)(xl) - WTeach(m22, 30.0, 1, 0.8, 0.95, 0.0)(xl)).abs().max()):.2e}")
