"""Checks for rtr.py (step 1): (1) dw = 0 equals g1 exactly on a real 20 ms dash input; (2) wheels, hips and front legs
bit-identical to g1 with dw = 1; (3) the Jacobian map reproduces the rear default-pose numbers (10 mm forward = thigh
-0.0197, knee -0.0155); (4) how often and how much the offset is active on the dash input. Usage: python rtr_check.py"""
import glob
import numpy as np
import torch
import rtr

G1 = r"D:\inter iit\collab\obj5\pk\g1\final.pt"
X = torch.tensor(np.load(glob.glob(r"D:\inter iit\collab\obj5\rt_runs\g1\subon_w34_l20_s0\**\timeseries.npz", recursive=True)[0])["net_in"])
g1 = torch.jit.load(G1)
r0 = rtr.build(G1, r"D:\inter iit\collab\obj5\pk_rt0.pt", 0.0)
r1 = rtr.build(G1, r"D:\inter iit\collab\obj5\pk_rt1.pt", 1.0)
with torch.no_grad():
    a, b0, b1 = g1(X), r0(X), r1(X)
print("(1) dw=0 vs g1 max |diff|:", float((b0 - a).abs().max()))
keep = [i for i in range(16) if i not in (9, 10, 13, 14)]
print("(2) dw=1, untouched outputs max |diff|:", float((b1[:, keep] - a[:, keep]).abs().max()))
th, kn = torch.tensor([0.87]), torch.tensor([-1.37528])
a11 = -rtr.L1 * torch.cos(th) - rtr.L2 * torch.cos(th + kn); a12 = -rtr.L2 * torch.cos(th + kn)
a21 = rtr.L1 * torch.sin(th) + rtr.L2 * torch.sin(th + kn); a22 = rtr.L2 * torch.sin(th + kn)
det = a11 * a22 - a12 * a21
dx = 0.010
print("(3) rear +10 mm forward: thigh %.4f knee %.4f (facts: -0.0197 / -0.0155)" % (float(a22 * dx / det), float(-a21 * dx / det)))
d = (b1 - a)[:, [9, 10, 13, 14]] * 0.25
act = (d.abs().sum(1) > 1e-9)
print("(4) offset active on %.1f %% of ticks; max |dq| thigh %.3f knee %.3f rad; median when active %.4f rad" % (
    100 * float(act.float().mean()), float(d[:, [0, 2]].abs().max()), float(d[:, [1, 3]].abs().max()),
    float(d[act].abs().median()) if bool(act.any()) else 0.0))
