"""Wheel request at cruise (t > 6 s after the command step): mean wheel target (5 x action), mean wheel speed, and the
request / DC-limit ratio 0.5 (target - w) / (14 (1 - w / 45)), per arm, W 34, 0 ms, seeds 0-2. Tests whether model_5500
asks its wheels for '40-wheel' targets (teacher view x 40/W, targets not mapped back)."""
import glob, os
import numpy as np

B = r"D:\inter iit\collab\obj5\rt_runs"
WH = [3, 7, 11, 15]
for arm in ("g1", "m26", "x5500"):
    rows = []
    for s in (0, 1, 2):
        f = glob.glob(os.path.join(B, arm, f"subon_w34_l0_s{s}", "**", "timeseries.npz"), recursive=True)
        if not f:
            continue
        z = dict(np.load(f[0]))
        t0 = float(z["t"][np.argmax(z["cmd_vx"] > 0.1)])
        m = z["t"] - t0 > 6.0
        tgt = 5.0 * z["actions"][m][:, WH]
        w = z["jvel"][m][:, WH]
        lim = 14.0 * np.clip(1.0 - w / 45.0, 0.05, 1.0)
        ratio = 0.5 * (tgt - w) / lim
        rows.append((tgt.mean(), w.mean(), np.median(ratio), (ratio >= 0.95).mean()))
    r = np.array(rows)
    print(f"{arm:6s} cruise: wheel target {r[:, 0].mean():5.1f} rad/s, wheel speed {r[:, 1].mean():5.1f}, "
          f"median request / limit {r[:, 2].mean():.2f}, share of request >= 0.95 limit {100 * r[:, 3].mean():.0f} %")
