"""Gear-3 rig, step 3 seed (4 Dec): extract m36b's sprint gait as a per-leg periodic pattern.
Input: run dirs made by eval_obj4_sub (timeseries.npz = 50 Hz policy actions, sub.npz = physics-rate data).
Clock: FL touchdowns (25 ms mean of Fz > 20 N; the front contacts are clean) cut the sprint into strides; phase of FL runs
0 -> 1 linearly in each stride. The other legs' phases = FL phase - their offset, the offset being the fundamental-
harmonic phase lag of each thigh angle behind FL's (the rear contacts chatter, so no rear touchdowns are used).
Joint targets = action x scale + default (wheels: action x 5 rad/s). Front legs share one pattern, rear legs one (right
hips mirrored). Fourier fit with K harmonics per joint vs the leg's own phase. Writes JSON for g3_takeover.py.
Usage: python g3_extract.py <out.json> <run dir> [...] [--t0 6] [--k 5]"""
import json, os, sys
import numpy as np
import yaml
argv = sys.argv[1:]
T0 = float(argv[argv.index("--t0") + 1]) if "--t0" in argv else 6.0
K = int(argv[argv.index("--k") + 1]) if "--k" in argv else 5
pos = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or not argv[i - 1].startswith("--"))]
out_json, dirs = pos[0], pos[1:]
DEP = r"D:\inter iit\collab\obj5\pk\m36b_6997\deploy.yaml"
cfg = yaml.safe_load(open(DEP))
default = np.asarray(cfg["default_joint_pos"], float)
scale = np.array([0.125, 0.25, 0.25, 5.0] * 4)
ispos = np.array([1.0, 1.0, 1.0, 0.0] * 4)
LEFT = np.array([1.0, -1.0, 1.0, -1.0])
def basis(ph):
    cols = [np.ones_like(ph)]
    for k in range(1, K + 1):
        cols += [np.cos(2 * np.pi * k * ph), np.sin(2 * np.pi * k * ph)]
    return np.stack(cols, 1)
samples = {"front": [], "rear": []}
periods, offs, duty = [], {1: [], 2: [], 3: []}, {"front": [], "rear": []}
for d in dirs:
    ts = np.load(os.path.join(d, "timeseries.npz"), allow_pickle=True)
    sb = np.load(os.path.join(d, "sub.npz"), allow_pickle=True)
    t50 = ts["t"]; tgt = ts["actions"] * scale + ispos * default
    t = sb["t"]; F = sb["F"]; q = sb["q"]; dt = float(np.median(np.diff(t)))
    ms = t >= t[0] + T0
    kk = max(1, int(round(0.025 / dt)))
    con = np.stack([np.convolve(F[:, i, 2], np.ones(kk) / kk, mode="same") for i in range(4)], 1) > 20.0
    dd = np.diff(con[:, 0].astype(int)); s = np.where(dd == 1)[0] + 1; e = np.where(dd == -1)[0] + 1
    td = []
    for a in s:
        b = e[e > a]
        if len(b) and (b[0] - a) * dt > 0.015 and t[a] >= t[0] + T0 and (not td or t[a] - td[-1] > 0.12):
            td.append(t[a])
    td = np.array(td)
    per = float(np.median(np.diff(td))); periods.append(per)
    # thigh fundamental phase lags behind FL
    x = q[ms, 1] - q[ms, 1].mean(); tt = t[ms]
    f0 = 1.0 / per
    ex = np.exp(-2j * np.pi * f0 * (tt - tt[0]))
    p = [np.angle(np.sum((q[ms, 1 + 4 * i] - q[ms, 1 + 4 * i].mean()) * ex)) for i in range(4)]
    off = [0.0] + [((p[0] - p[i]) / (2 * np.pi)) % 1.0 for i in (1, 2, 3)]
    for i in (1, 2, 3):
        offs[i].append(off[i])
    # FL phase at the 50 Hz samples
    phFL = np.full(len(t50), np.nan)
    for a, b in zip(td[:-1], td[1:]):
        if 0.8 * per < b - a < 1.25 * per:
            mm = (t50 >= a) & (t50 < b)
            phFL[mm] = (t50[mm] - a) / (b - a)
    ok = ~np.isnan(phFL)
    for i in range(4):
        typ = "front" if i < 2 else "rear"
        duty[typ].append(con[ms, i].mean())
        ph = (phFL[ok] - off[i]) % 1.0
        v = tgt[ok, 4 * i:4 * i + 4].copy()
        v[:, 0] *= LEFT[i]                       # hip: outward positive on both sides
        samples[typ].append(np.concatenate([ph[:, None], v], 1))
res = {"T": float(np.median(periods)), "K": K, "source": dirs}
for i, nm in ((1, "FR"), (2, "RL"), (3, "RR")):
    res[f"off_{nm}"] = float(np.angle(np.mean(np.exp(2j * np.pi * np.array(offs[i])))) / (2 * np.pi) % 1.0)
for typ in ("front", "rear"):
    S = np.concatenate(samples[typ], 0)
    B = basis(S[:, 0])
    coef, r2 = [], []
    for c in range(4):
        y = S[:, 1 + c]
        w, *_ = np.linalg.lstsq(B, y, rcond=None)
        r = y - B @ w
        coef.append(w.tolist()); r2.append(float(1 - r.var() / max(y.var(), 1e-12)))
    res[typ] = {"coef": coef, "r2": r2, "n": int(len(S)), "duty": float(np.mean(duty[typ]))}
json.dump(res, open(out_json, "w"), indent=1)
print(f"T {res['T'] * 1000:.0f} ms | offsets behind FL: FR {res['off_FR']:.2f} RL {res['off_RL']:.2f} RR {res['off_RR']:.2f}")
for typ in ("front", "rear"):
    print(f"{typ}: n {res[typ]['n']}, duty {res[typ]['duty']:.2f}, fit R2 hip/thigh/calf/wheel " + " ".join(f"{v:.2f}" for v in res[typ]["r2"]))
