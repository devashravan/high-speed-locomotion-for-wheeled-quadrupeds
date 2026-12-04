"""Launch analysis (4 Dec, team lead: "m26 takes too much time to accelerate and take up its running stride; if the
command is 7 it has to stride ASAP"). From rt_runs/<arm>/subon_w<W>_l<L>_s<seed>, all times measured from the command
step (the evaluator stands ~1.1 s first): speed milestones, first wheel lift (any wheel without contact for >= 30 ms),
stride established (all 4 wheels have lifted at least once), distance milestones, pitch in the first 3 s, and for g1-based
arms the wrapper's gate s(t) recomputed from the logged policy input.
Usage: python launch.py <W> <L> <arm> [<arm> ...] [--trace arm seed]"""
import glob, os, sys
import numpy as np
import torch

BASE = r"D:\inter iit\collab\obj5\rt_runs"
PK = r"D:\inter iit\collab\obj5\pk"
GATED = ("g1", "adv90")


def first_cross(t, v, x):
    v = np.where(t >= 0, v, -1e9)
    i = np.argmax(v >= x)
    return float(t[i]) if v[i] >= x else float("nan")


def analyse(arm, W, L, s, trace=False, tag=""):
    d = os.path.join(BASE, arm, f"subon_w{W}_l{L}_s{s}{tag}")
    if not os.path.exists(os.path.join(d, "sub.npz")):
        return None
    ts = dict(np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]))
    with np.load(os.path.join(d, "sub.npz")) as z:
        st, nc, dt = z["t"], z["nc"], float(z["sim_dt"])
    t0 = float(ts["t"][np.argmax(ts["cmd_vx"] > 0.1)])
    t, vx, pitch = ts["t"] - t0, ts["vx"], np.degrees(ts["pitch"])
    st = st - t0
    out = {f"v{x}": first_cross(t, vx, x) for x in (2, 3, 4, 5, 6)}
    off = nc == 0
    need = int(round(0.03 / dt))
    lift = []
    for k in range(4):
        run, first = 0, np.nan
        for i in range(len(st)):
            if st[i] < 0:
                continue
            run = run + 1 if off[i, k] else 0
            if run >= need:
                first = st[i - need + 1]
                break
        lift.append(first)
    out["lift1"] = float(np.nanmin(lift)) if not np.all(np.isnan(lift)) else float("nan")
    out["lift4"] = float(np.max(lift))
    x = np.cumsum(np.where(t >= 0, vx, 0.0)) * (t[1] - t[0])
    out["t10m"] = first_cross(t, x, 10.0)
    out["t20m"] = first_cross(t, x, 20.0)
    m = (t >= 0) & (t < 3.0)
    out["pitch_min"] = float(pitch[m].min())
    out["pitch_max"] = float(pitch[m].max())
    X = ts["net_in"]
    w = X[:, 150:246].reshape(-1, 6, 16)[:, -1][:, [3, 7, 11, 15]] / 0.05
    g = None
    if arm in GATED:
        net = torch.jit.load(os.path.join(PK, "g1", "final.pt"), map_location="cpu")
        with torch.no_grad():
            g = net.gate(torch.tensor(X, dtype=torch.float32)).numpy()
        out["gate_on"] = first_cross(t, g, 0.5)
    if trace:
        print(f"  trace {arm} s{s}:  t     vx    wheel  pitch  gate")
        for k in range(int(np.argmax(t >= -0.1)), min(len(t), 400), 10):
            gs = f"{g[k]:.2f}" if g is not None else "-"
            print(f"           {t[k]:5.2f}  {vx[k]:5.2f}  {w[k].mean():5.1f}  {pitch[k]:+5.1f}  {gs}")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    tr = None
    tag = ""
    if "--tag" in a:
        i = a.index("--tag")
        tag = a[i + 1]
        a = a[:i] + a[i + 2:]
    if "--trace" in a:
        i = a.index("--trace")
        tr = (a[i + 1], int(a[i + 2]))
        a = a[:i]
    W, L, arms = int(a[0]), int(a[1]), a[2:]
    keys = ["v2", "v3", "v4", "v5", "v6", "lift1", "lift4", "t10m", "t20m", "pitch_min", "pitch_max", "gate_on"]
    print(f"== launch, W {W}, {L} ms, command 7 m/s: time (s) after the command step to reach speed / first wheel lift / "
          f"all 4 wheels lifted / distance; pitch deg in first 3 s")
    print("  arm    seed " + " ".join(f"{k:>9s}" for k in keys))
    for arm in arms:
        for s in (0, 1, 2):
            r = analyse(arm, W, L, s, trace=(tr is not None and tr[0] == arm and tr[1] == s), tag=tag)
            if r is None:
                continue
            print(f"  {arm:6s} s{s}   " + " ".join(f"{r.get(k, float('nan')):9.2f}" for k in keys))
