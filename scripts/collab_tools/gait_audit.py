"""Sprint gait audit (26 Nov, ChatGPT Round 95 3.1, the part we can get from the evaluator's 50 Hz timeseries).
For each label, runs <root>/<label>_s<seed>/timeseries.npz, cruise window = samples with vx >= 0.95 x held speed after
the launch. Per label (mean over seeds):
  cadence (touchdowns per s per leg), duty per leg (wheel centre <= r + 15 mm by full FK), all-wheels-up flight share,
  mean stance / swing duration, thigh and calf: share of motoring samples at >= 95 % of the measured-curve torque
  envelope (saturated) and mean positive / negative mechanical power per joint group, wheel joint speed p95 / share > 40.
Envelope (judge's dyno P50): hip / thigh 38.7 N.m to 9.94 rad/s, linear to 0 at 24.33; calf 77.4 N.m to 4.97 rad/s,
linear to 0 at 12.16. Usage (Mars): gait_audit.py <root> <label> [...]"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import LIFT, R_WHEEL, wheel_tracks  # noqa: E402

ROOT, LABS = sys.argv[1], sys.argv[2:]
THIGH, CALF, WHEEL = [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]


def env_lim(w, tp, wc, w0):
    w = np.abs(w)
    return np.where(w <= wc, tp, np.clip(tp * (w0 - w) / (w0 - wc), 0.0, None))


def one(path):
    z = np.load(path)
    t, vx = z["t"], z["vx"]
    held = np.median(vx[vx > 0.8 * vx.max()])
    i0 = np.nonzero(vx >= 0.95 * held)[0]
    if i0.size < 50:
        return None
    w = np.zeros_like(vx, dtype=bool)
    w[i0[0]:] = True
    w &= vx >= 0.9 * held
    idx = np.nonzero(w)[0]
    pos, _ = wheel_tracks(z, idx)
    down = (pos[..., 2] - R_WHEEL) <= LIFT                       # [n, 4]
    dur = len(idx) * 0.02
    td = (np.diff(down.astype(int), axis=0) == 1).sum(0)
    stance, swing = [], []
    for j in range(4):
        d = down[:, j].astype(int)
        edges = np.nonzero(np.diff(d))[0]
        segs = np.diff(edges) * 0.02
        if edges.size > 2:
            first_is_down = d[edges[0] + 1] == 1
            stance += list(segs[0::2] if first_is_down else segs[1::2])
            swing += list(segs[1::2] if first_is_down else segs[0::2])
    tau, qd = z["tau"][idx], z["jvel"][idx]
    res = dict(held=held, cad=td.mean() / dur, duty=down.mean(0), flight=(~down).all(1).mean(),
               stance=np.mean(stance) if stance else np.nan, swing=np.mean(swing) if swing else np.nan)
    for name, cols, tp, wc, w0 in (("thigh", THIGH, 38.7, 9.94, 24.33), ("calf", CALF, 77.4, 4.97, 12.16)):
        tt, ww = tau[:, cols], qd[:, cols]
        mot = tt * ww > 0
        lim = env_lim(ww, tp, wc, w0)
        sat = (np.abs(tt) >= 0.95 * lim) & mot
        res[name + "_sat"] = sat.sum() / max(mot.sum(), 1)
        pw = (tt * ww).sum(1)
        res[name + "_pp"], res[name + "_pn"] = np.clip(pw, 0, None).mean(), np.clip(pw, None, 0).mean()
    wv = np.abs(qd[:, WHEEL])
    res["w95"], res["w40"] = np.percentile(wv, 95), (wv > 40).mean()
    return res


print("label | held | cadence Hz/leg | duty FL FR RL RR | flight | stance swing ms | thigh sat P+ P- W | calf sat P+ P- W "
      "| wheel p95 >40")
for lab in LABS:
    rs = [r for r in (one(f) for f in sorted(glob.glob(os.path.join(ROOT, f"{lab}_s*", "timeseries.npz")))) if r]
    if not rs:
        print(lab, "no runs")
        continue
    g = lambda k: np.nanmean([r[k] for r in rs], axis=0)  # noqa: E731
    print(f"{lab:5s} | {g('held'):.2f} | {g('cad'):.2f} | {' '.join(f'{v:.2f}' for v in g('duty'))} | {100 * g('flight'):4.1f} % | "
          f"{1000 * g('stance'):4.0f} {1000 * g('swing'):4.0f} | {100 * g('thigh_sat'):3.0f} % {g('thigh_pp'):4.0f} {g('thigh_pn'):5.0f} | "
          f"{100 * g('calf_sat'):3.0f} % {g('calf_pp'):4.0f} {g('calf_pn'):5.0f} | {g('w95'):4.1f} {100 * g('w40'):4.1f} %")
