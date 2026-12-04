"""Offline: command X6 delivers vs command X6Q delivers (kq 0.5 / 1.0) on recorded inputs (open loop: the inputs come from
the recorded model, not the teacher). Flat dashes (rt3x, rt03, m34) and m34 / m26 rough runs (uneven 2 / 4 cm, blocks)."""
import glob, os, sys
import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from x6qteach import X6Q
est = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu").base.estimator
idp = torch.nn.Identity()
M = {kq: X6Q(idp, est, 3.0, kq, 3.0, 2.0) for kq in (0.0, 0.5, 1.0)}
sets = {
    "flat rt3x/rt03": [d for a in ("rt3x", "rt03") for d in glob.glob(os.path.join(H, "rt_runs", a, "subon_w3[345]_l0_s?"))],
    "flat 20ms rt03/x6k3/g1": [d for a in ("rt03", "g1") for d in glob.glob(os.path.join(H, "rt_runs", a, "subon_w3[345]_l20_s?"))],
    "uneven 2 cm": glob.glob(os.path.join(H, "rt_runs", "*", "subon_*_un2")),
    "uneven 4 cm": glob.glob(os.path.join(H, "rt_runs", "*", "subon_*_un4")),
    "blocks 10 cm": glob.glob(os.path.join(H, "rt_runs", "*", "subon_*_blk")),
}
for name, ds in sets.items():
    X = [np.load(os.path.join(d, "timeseries.npz"))["net_in"].astype(np.float32) for d in ds
         if os.path.exists(os.path.join(d, "timeseries.npz"))]
    if not X:
        print(name, "- none"); continue
    X = torch.from_numpy(np.concatenate(X))
    with torch.no_grad():
        c0 = M[0.0].command(X)
        out = [f"{name:24s} ({len(ds):2d} runs, {X.shape[0]:6d} steps) X6 cmd mean {float(c0.mean()):.2f}"]
        for kq in (0.5, 1.0):
            d = c0 - M[kq].command(X)
            out.append(f"kq {kq}: drop mean {float(d.mean()):.2f} p90 {float(d.quantile(0.9)):.2f} max {float(d.max()):.2f} "
                       f"active {100 * float((d > 0.01).float().mean()):4.1f} %")
    print(" | ".join(out))
