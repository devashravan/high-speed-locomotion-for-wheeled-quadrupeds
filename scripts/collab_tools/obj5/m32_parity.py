"""Parity (Codex 251): the m32 hold-correction math (copied from patch_m32.py's block, applied to every row) vs the
wrappers kcap (wheel only) -> kret -> joff around the same parent, on identical saved observations
(x6_parity_inputs.npy). Parent = m26 jit. Expect max |diff| ~ float precision."""
import os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from kcap import KCap
from kret import KRet
from joff import JOff
from kfront import KFront

WHEELS = (3, 7, 11, 15)
parent = torch.jit.load(os.path.join(H, "pk", "m26", "final.pt"), map_location="cpu")
X = torch.tensor(np.load(os.path.join(H, "x6_parity_inputs.npy")))
wa32, wt32, ta32, to32 = 0.90, 27.0, 0.10, 0.03
with torch.no_grad():
    tgt = parent(X).clone()
    a = X
    h32 = a.shape[-1] // 60
    jp32 = h32 * 9 + 16 * (h32 - 1)
    jv32 = h32 * 25 + 16 * (h32 - 1)
    g32 = torch.ones(a.shape[0])
    wn32 = a[:, jv32:jv32 + 16][:, list(WHEELS)] / 0.05
    hi32 = (wn32 + wa32 * 14.0 * (1.0 - wn32 / 45.0).clamp(0.0, 2.0) / 0.5) / 5.0
    tw32 = tgt[:, list(WHEELS)]
    capd32 = torch.where(wn32 > wt32, torch.minimum(tw32, hi32), tw32).clamp(-9.0, 9.0)
    tgt[:, list(WHEELS)] = tw32 + g32.unsqueeze(1) * (capd32 - tw32)
    for col in (10, 14):
        q32 = a[:, jp32 + col] - 1.37528
        dq32 = a[:, jv32 + col] / 0.05
        tr32 = ((-q32 - 1.45) / 0.20).clamp(0.0, 1.0) * ((-dq32 - 8.0) / 2.0).clamp(0.0, 1.0)
        tgt[:, col] = tgt[:, col] + g32 * ta32 * tr32 / 0.25
    for col in (9, 13):
        tgt[:, col] = tgt[:, col] + g32 * to32 / 0.25
    fa32 = 0.08
    for col in (2, 6):
        qf32 = a[:, jp32 + col] - 1.44
        vf32 = a[:, jv32 + col] / 0.05
        gf32 = ((vf32 - 8.0) / 2.0).clamp(0.0, 1.0) * ((qf32 + 0.08 * vf32 + 1.10) / 0.24).clamp(0.0, 1.0)
        tgt[:, col] = tgt[:, col] - g32 * fa32 * gf32 / 0.25
    w1 = KCap(parent, 0.90, 0.0, True, wa32, wt32, 99.0)
    w2 = KRet(w1, ta32, 1.45, 0.20, 8.0, 2.0)
    w3 = JOff(w2, [9, 13], [to32, to32])
    w4 = KFront(w3, fa32, 8.0, 2.0, 0.08, 1.10, 0.24)
    ref = w4(X)
    print("front trim active rows:", int((gf32 > 0).sum()), "of", X.shape[0])
d = (tgt - ref).abs()
print("max |diff| all", float(d.max()), "| wheels", float(d[:, list(WHEELS)].max()), "| knees", float(d[:, [10, 14]].max()),
      "| thighs", float(d[:, [9, 13]].max()), "| front calves", float(d[:, [2, 6]].max()),
      "| others", float(d[:, [0, 1, 4, 5, 8, 12]].max()))
cap_rows = ((capd32 - tw32).abs() > 1e-6).any(dim=1).float().mean()
print(f"rows where the wheel cap acts: {100 * float(cap_rows):.1f} % of {X.shape[0]} (model_5500 dash inputs)")
