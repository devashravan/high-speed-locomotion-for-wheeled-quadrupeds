"""Generic teacher-jit parity: run a jit on saved policy inputs (x6_parity_inputs.npy = model_5500's own dash inputs) on a
device; on cpu save the reference <name>_ref.npy, on another device compare with it.
Usage: python jit_parity.py <jit path> <name> [device]"""
import os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
path, name = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
m = torch.jit.load(path, map_location=dev)
X = np.load(os.path.join(H, "x6_parity_inputs.npy"))
with torch.no_grad():
    out = m(torch.tensor(X, device=dev)).cpu().numpy()
ref = os.path.join(H, f"{name}_ref.npy")
if dev == "cpu":
    np.save(ref, out)
    print("saved CPU reference", out.shape, "finite", bool(np.isfinite(out).all()))
else:
    print(f"{dev} vs laptop CPU: max |diff|", float(np.abs(out - np.load(ref)).max()))
print("ok on", dev, torch.__version__)
