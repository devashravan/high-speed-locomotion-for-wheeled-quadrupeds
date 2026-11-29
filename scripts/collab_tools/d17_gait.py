"""Does it lift its feet? Measured from the CONTACT FORCES, not from geometry (the team lead 28 Nov: my "it already lifts its
feet above 5.5 m/s" was challenged). Judge-style evaluator with the wheel log on (XT_EVAL_WHEEL_LOG=1: per policy step
the ground force on each wheel), measured law, obs noise 1, --seed 0, noise seeds 0-1, 10 s per case, heading hold off.
A wheel is "in the air" in a step when its vertical ground force is below 10 N (robot weight 224 N, 56 N per wheel).
Per case and wheel (FL FR RL RR), last 6 s:
  air %        share of steps with the wheel unloaded
  lifts/s      unloaded spells per second that last >= 60 ms (3 steps) - a real swing, not a bounce
  swing ms     mean length of those spells;   clear mm = mean of the highest wheel-centre height above rolling height
               reached in them (forward kinematics on the logged base pose and joints)
  scrub        mean sideways speed (m/s) of the wheel along its axle while LOADED
and for the robot: share of steps with all four wheels unloaded, achieved vx / wz.
Usage (Mars ~/claude_stab): d17_gait.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402
sys.argv = _argv

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CASES = [(0.0, 1.0), (0.0, 0.5),
         (1.0, 0.0), (1.0, 0.5), (2.0, 0.0), (2.0, 0.5), (2.0, 1.0), (3.0, 0.0), (3.0, 0.5), (4.0, 0.0), (4.0, 0.5),
         (4.0, 1.0), (5.0, 0.0), (5.0, 0.5), (6.0, 0.0), (6.0, 0.5), (6.0, -0.5), (6.0, 1.0), (7.0, 0.0), (7.0, 0.5),
         (7.0, 1.0)]
if os.environ.get("XT_D17_CASES"):                       # "vx:wz,vx:wz,..." replaces the default case list
    CASES = [tuple(float(v) for v in c.split(":")) for c in os.environ["XT_D17_CASES"].split(",")]
F_ON, MIN_SWING = 10.0, 3


def run(lab, pol, vx, wz, s):
    out = os.path.join(OUT, lab, f"G__vx{vx:g}_wz{wz:+g}__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [yg.PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "g", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "off",
             "--cmd-vel", f"{vx:g}", "0", f"{wz:g}", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": yg.RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1", "XT_EVAL_WHEEL_LOG": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=yg.RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, vx, wz, s, out


def read(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    n = min(len(t), len(z["wheel_force_w"]))
    idx = np.nonzero(t[:n] >= t[n - 1] - 6.0)[0]
    dt = float(np.median(np.diff(t[idx])))
    fz = np.abs(z["wheel_force_w"][idx][..., 2])
    air = fz < F_ON
    pos, ax = yg.wheel_tracks(z, idx)
    h = 1000.0 * (pos[..., 2] - yg.R_WHEEL)
    vel = np.diff(pos, axis=0) / dt
    axh = ax[1:] / np.maximum(np.linalg.norm(ax[1:, :, :2], axis=-1, keepdims=True), 1e-6)
    side = np.abs((vel[..., :2] * axh[..., :2]).sum(-1))
    span = len(idx) * dt
    r = dict(air=100 * air.mean(0), allair=100 * float(air.all(1).mean()), vx=float(z["vx"][idx].mean()),
             wz=float(z["wz"][idx].mean()), lifts=np.zeros(4), swing=np.full(4, np.nan), clear=np.full(4, np.nan),
             scrub=np.full(4, np.nan), fmean=fz.mean(0),
             v="fell" if mt.get("fell") else "self" if mt.get("self_collision") else "ok")
    for j in range(4):
        a = air[:, j].astype(int)
        up = np.nonzero(np.diff(a) == 1)[0] + 1
        dn = np.nonzero(np.diff(a) == -1)[0] + 1
        lens, tops = [], []
        for u in up:
            e = dn[dn > u]
            end = int(e[0]) if e.size else len(a)
            if end - u >= MIN_SWING:
                lens.append((end - u) * dt)
                tops.append(float(h[u:end, j].max()))
        r["lifts"][j] = len(lens) / span
        if lens:
            r["swing"][j] = 1000 * float(np.mean(lens))
            r["clear"][j] = float(np.mean(tops))
        g = ~air[1:, j]
        if g.any():
            r["scrub"][j] = float(side[:, j][g].mean())
    return r


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, vx, wz, s) for vx, wz in CASES for s in (0, 1) for lab, pol in POL.items()]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "16"))) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res, bad = {}, 0
for lab, vx, wz, s, out in done:
    try:
        res.setdefault((vx, wz, lab), []).append(read(out))
    except Exception as e:                                           # noqa: BLE001
        bad += 1
        print("FAILED", lab, vx, wz, s, type(e).__name__, str(e)[:100])
print(f"runs {len(done)}, unreadable {bad}; wheel in the air = vertical ground force < {F_ON:g} N; a lift = unloaded for >= {MIN_SWING * 20} ms")
print("command vx  wz | label        | got vx   wz  | air % FL FR RL RR | lifts/s FL  FR  RL  RR | swing ms FL  FR  RL  RR | clear mm FL FR RL RR | "
      "scrub m/s FL   FR   RL   RR  | all 4 off % | load N FL FR RL RR | ok")
m = lambda rs, k: np.nanmean([x[k] for x in rs], axis=0)  # noqa: E731
for vx, wz in CASES:
    for lab in POL:
        rs = res.get((vx, wz, lab))
        if not rs:
            continue
        f = lambda a, w, p: " ".join(f"{v:{w}.{p}f}" for v in a)  # noqa: E731
        print(f"   {vx:4.1f} {wz:+5.1f} | {lab:12s} | {m(rs, 'vx'):+5.2f} {m(rs, 'wz'):+5.2f} | {f(m(rs, 'air'), 3, 0)}       | "
              f"{f(m(rs, 'lifts'), 4, 2)}    | {f(m(rs, 'swing'), 4, 0)}      | {f(m(rs, 'clear'), 3, 0)}     | "
              f"{f(m(rs, 'scrub'), 4, 2)}     | {m(rs, 'allair'):5.1f}       | {f(m(rs, 'fmean'), 3, 0)}    | {' '.join(x['v'] for x in rs)}")
print("GAIT_DONE")
