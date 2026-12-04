"""Compare two policy jits on saved real dash inputs (x6_parity_inputs.npy) and on the same inputs with extra roll/pitch shake.
Usage: python cmp_jits.py <jit a> <jit b>"""
import os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
a = torch.jit.load(sys.argv[1], map_location="cpu")
b = torch.jit.load(sys.argv[2], map_location="cpu")
X = torch.tensor(np.load(os.path.join(H, "x6_parity_inputs.npy")))
with torch.no_grad():
    print(f"real dash inputs ({X.shape[0]}): max |a - b| {float((a(X) - b(X)).abs().max()):.3e}")
    Xs = X.clone()
    h = X.shape[1] // 60
    Xs[:, 3 * h:6 * h] *= 3.0                                       # 3x the measured angular velocities
    print(f"same inputs, 3x shake: max |a - b| {float((a(Xs) - b(Xs)).abs().max()):.3e}")
