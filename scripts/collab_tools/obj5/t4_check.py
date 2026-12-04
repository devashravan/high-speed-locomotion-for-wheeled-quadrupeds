"""Unit checks for t4teach.py before any screen:
 1. calibration reproduces the knots and is monotonic;
 2. command 0 rows: T4a and T4b equal m22 exactly (gate closed);
 3. T4b at W 40 equals m22 for any command (factor 1);
 4. on logged m26 / g1 inputs (W 34, cmd 7 dash): gate opening time vs g1's, and gate value when the robot is at or
    above the command (should be ~0)."""
import glob, os, sys
import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from t4teach import T4, KNOTS

par = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu")
m22 = par
ta = T4(par, 0, 34.0, 0.2, 0.0)
tb = T4(par, 1, 34.0, 0.2, 0.0)
tb40 = T4(par, 1, 40.0, 0.2, 0.0)
with torch.no_grad():
    kx = torch.tensor([k[0] for k in KNOTS]); ky = torch.tensor([k[1] for k in KNOTS])
    print("1. calib at knots max |err|", float((ta.calib(kx) - ky).abs().max()))
    v = torch.linspace(0, 7, 701); c = ta.calib(v)
    print("   monotonic:", bool((c[1:] >= c[:-1] - 1e-6).all()), "| calib(7) =", float(c[-1]))
    torch.manual_seed(0)
    x = torch.randn(256, 360) * 0.3
    x[:, 0:18] = 0.0                                        # all command frames zero
    print("2. cmd 0: T4a vs m22", float((ta(x) - m22(x)).abs().max()), "| T4b vs m22", float((tb(x) - m22(x)).abs().max()))
    x2 = torch.randn(256, 360) * 0.3
    x2[:, 15] = 7.0
    print("3. T4b W 40 vs m22 (cmd 7)", float((tb40(x2) - m22(x2)).abs().max()))
    g1 = torch.jit.load(os.path.join(H, "pk", "g1", "final.pt"), map_location="cpu")
    for arm in ("m26", "g1"):
        f = glob.glob(os.path.join(H, "rt_runs", arm, "subon_w34_l0_s0", "**", "timeseries.npz"), recursive=True)[0]
        z = dict(np.load(f))
        t0 = float(z["t"][np.argmax(z["cmd_vx"] > 0.1)])
        X = torch.tensor(z["net_in"], dtype=torch.float32)
        sa = ta.gate(X).numpy(); sg = g1.gate(X).numpy()
        t = z["t"] - t0
        on_a = t[np.argmax((t >= 0) & (sa > 0.5))]; on_g = t[np.argmax((t >= 0) & (sg > 0.5))]
        print(f"4. {arm} W34 dash: T4 gate > 0.5 first at {on_a:.2f} s, g1 gate at {on_g:.2f} s; mean T4 gate after 6 s "
              f"{sa[t > 6].mean():.2f} (g1 {sg[t > 6].mean():.2f})")
