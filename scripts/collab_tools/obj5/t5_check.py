"""T5 (t4teach.py mode 2) unit checks: identity with m22 at command 0; compiles to TorchScript; on the logged m26 W 34
dash, the shown wheel level vs the true wheel speed and body speed (sanity of the speed-consistent view)."""
import glob, os, sys
import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from t4teach import T4, build

par = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu")
t5 = T4(par, 2, 34.0, 0.2, 0.0)
torch.manual_seed(0)
x = torch.randn(256, 360) * 0.3
x[:, 0:18] = 0.0
with torch.no_grad():
    print("T5 at command 0 vs m22: max |diff|", float((t5(x) - par(x)).abs().max()))
build(os.path.join(H, "pk", "id", "final.pt"), os.path.join(H, "t5_script_test.pt"), 2, 34, 0.2, 0.0)
print("T5 compiles to TorchScript")
f = glob.glob(os.path.join(H, "rt_runs", "m26", "subon_w34_l0_s0", "**", "timeseries.npz"), recursive=True)[0]
z = dict(np.load(f))
t0 = float(z["t"][np.argmax(z["cmd_vx"] > 0.1)])
X = torch.tensor(z["net_in"], dtype=torch.float32)
with torch.no_grad():
    vh = par.base.estimator(X[:, 18:342])[:, 0]
    wv = torch.clamp(t5.calib(vh) / 0.086, 0.0, 40.0).numpy()
    s = t5.gate(X).numpy()
t = z["t"] - t0
w = np.abs(z["jvel"][:, [3, 7, 11, 15]]).mean(1)
for tt in (0.2, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
    k = int(np.argmin(np.abs(t - tt)))
    print(f"  t {tt:4.1f} s: vx {z['vx'][k]:.2f}  real wheel {w[k]:5.1f}  speed-consistent level {wv[k]:5.1f}  gate s {s[k]:.2f}  "
          f"shown level {max(wv[k], 37 * s[k]):5.1f}")
