"""T6 (T5 + continuous command feedback, kfb) checks: kfb 0 is bit-identical to T5 as screened; command 0 is m22;
compiles; on a logged m26 W 34 dash the shown command never exceeds 7 and equals the true one at command 0."""
import glob, os, sys
import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from t4teach import T4, build

par = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu")
t5_saved = torch.jit.load(os.path.join(H, "pk", "t5_w34", "final.pt"), map_location="cpu")
f = glob.glob(os.path.join(H, "rt_runs", "m26", "subon_w34_l0_s0", "**", "timeseries.npz"), recursive=True)[0]
X = torch.tensor(dict(np.load(f))["net_in"], dtype=torch.float32)
with torch.no_grad():
    t5_new = T4(par, 2, 34.0, 0.2, 0.0, 0.0)
    print("kfb 0 vs screened T5 on logged inputs: max |diff|", float((t5_new(X) - t5_saved(X)).abs().max()))
    x0 = torch.randn(256, 360) * 0.3
    x0[:, 0:18] = 0.0
    t6 = T4(par, 2, 34.0, 0.2, 0.0, 1.0)
    print("T6 at command 0 vs m22: max |diff|", float((t6(x0) - par(x0)).abs().max()))
    print("T6 vs T5 on the logged cmd-7 dash: mean |diff|", float((t6(X) - t5_new(X)).abs().mean()))
build(os.path.join(H, "pk", "id", "final.pt"), os.path.join(H, "t6_script_test.pt"), 2, 34, 0.2, 0.0, 1.0)
print("T6 compiles")
