"""Can m22's own speed estimator (v_hat inside the jit) tell the true forward speed on a slower wheel? Runs the m22 jit's
estimator on logged policy inputs (rt_runs/<arm>/subon_w<W>_l0_s0 timeseries net_in) and compares v_hat[0] with the
true body vx, overall and in speed bands. If it is accurate, a teacher gate can use it instead of the wheel-rim proxy."""
import glob, os
import numpy as np
import torch

H = r"D:\inter iit\collab\obj5"
m22w = torch.jit.load(os.path.join(H, "pk", "id", "final.pt"), map_location="cpu")
print("pk/id wrapper b =", float(m22w.b))
m22 = m22w.base


def vhat(x):
    parts = [x[:, a:b] for a, b in m22.slices]
    with torch.no_grad():
        return m22.estimator(torch.cat(parts, -1)).numpy()


for arm, W in (("m26", 34), ("x5500", 34), ("g1", 33), ("id", 40)):
    f = glob.glob(os.path.join(H, "rt_runs", arm, f"subon_w{W}_l0_s0", "**", "timeseries.npz"), recursive=True)
    if not f:
        print(arm, W, "no log"); continue
    z = dict(np.load(f[0]))
    t0 = float(z["t"][np.argmax(z["cmd_vx"] > 0.1)])
    m = z["t"] >= t0
    v = vhat(torch.tensor(z["net_in"][m], dtype=torch.float32))[:, 0]
    vx = z["vx"][m]
    w = np.abs(z["jvel"][m][:, [3, 7, 11, 15]]).mean(1)
    rim = 0.086 * w
    out = [f"{arm:6s} W {W}: v_hat - vx mean {np.mean(v - vx):+.2f} rms {np.sqrt(np.mean((v - vx) ** 2)):.2f} | rim-proxy - vx mean {np.mean(rim - vx):+.2f}"]
    for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
        b = (vx >= lo) & (vx < hi)
        if b.sum() > 5:
            out.append(f"   vx {lo}-{hi}: v_hat {np.mean(v[b]):.2f} rim {np.mean(rim[b]):.2f} true {np.mean(vx[b]):.2f}")
    print("\n".join(out))
