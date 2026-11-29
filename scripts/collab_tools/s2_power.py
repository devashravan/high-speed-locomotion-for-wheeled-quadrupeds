"""Mars side (28 Nov, the team lead: which motors are under-used in the sprint?). Straight runs from standing at command 7
(10 s, measured leg law, sensor noise on, noise seeds 0-2, wheel contact forces logged); last 6 s; per policy:
 A. per motor type and axle (mean of the two legs): speed range, torque peak / RMS, UTILISATION = |torque| / the limit
    at that speed (judge's dyno curve for hip / thigh, the same through the 2:1 gear for the knee, the 14 N m / 45 rad/s
    line for the wheel; plateau when braking) in stance and in swing, share of time >= 95 %, mechanical power
    (+ = motor adds energy) in stance / swing, absorbed power, peak power, and the best power the limit curve allows.
 B. per axle at the ground: stance share, wheel-centre speed over the ground minus rim speed (slip, + = the contact
    slides forward = friction brakes the robot), mean forward push and mean braking force, vertical load.
Usage (Mars ~/claude_stab): s2_power.py <out_dir> <label>=<jit> [...]      [XT_S2_CMD=7]"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CMD = float(os.environ.get("XT_S2_CMD", "7"))
R_WHEEL, F_ON = 0.086, 10.0
TYPES = ("hip", "thigh", "calf", "wheel")


def run(lab, pol, s):
    out = os.path.join(OUT, lab, f"S__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "s2", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "line",
             "--cmd-vel", f"{CMD:g}", "0", "0", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1", "XT_EVAL_WHEEL_LOG": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, s, out


def limit(w, tq, ty):
    """Torque available at joint speed w for the sign of tq (motoring = same sign as w), and the motoring curve."""
    aw = np.abs(w)
    if ty == "wheel":
        drive = np.clip(14.0 * (1.0 - aw / 45.0), 0.0, 14.0)
        brake = np.full_like(aw, 14.0)
    else:
        g = 2.0 if ty == "calf" else 1.0
        wm = aw * g
        t = np.clip(np.minimum(38.71, 53.34 - 0.9759 * wm - 0.04997 * wm * wm), 0.0, None)
        t = np.where(wm >= 24.33, 0.0, t)
        drive, brake = g * t, np.full_like(aw, 38.71 * g)
    return np.where(tq * w > 0, drive, brake), drive


def read(out):
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    n = min(len(t), len(z["wheel_force_w"]), len(z["jvel"]), len(z["tau"]), len(z["wheel_pos_w"]))
    idx = np.nonzero(t[:n] >= t[n - 1] - 6.0)[0]
    dt = float(np.median(np.diff(t[idx])))
    w, tq = z["jvel"][idx], z["tau"][idx]
    F = z["wheel_force_w"][idx]
    if F[..., 2].mean() < 0:                                   # make it the force ON the robot (up = +)
        F = -F
    on = np.abs(F[..., 2]) >= F_ON
    r = dict(vx=float(z["vx"][idx].mean()))
    for k, ty in enumerate(TYPES):
        for ax, legs in (("F", (0, 1)), ("R", (2, 3))):
            acc = []
            for leg in legs:
                j = 4 * leg + k
                lim, drive = limit(w[:, j], tq[:, j], ty)
                u = np.clip(np.abs(tq[:, j]) / np.maximum(lim, 1e-3), 0.0, 1.5)
                P = tq[:, j] * w[:, j]
                st, sw = on[:, leg], ~on[:, leg]
                acc.append([np.percentile(np.abs(w[:, j]), 99), np.abs(tq[:, j]).max(), np.sqrt((tq[:, j] ** 2).mean()),
                            u[st].mean() if st.any() else np.nan, u[sw].mean() if sw.any() else np.nan,
                            100 * (u >= 0.95).mean(), (np.maximum(P, 0) * st).mean(), (np.maximum(P, 0) * sw).mean(),
                            np.minimum(P, 0).mean(), P.max(), (drive * np.abs(w[:, j])).max()])
            r[(ty, ax)] = np.nanmean(acc, axis=0)
    pos = z["wheel_pos_w"][idx]
    vcx = np.gradient(pos[..., 0], dt, axis=0)                 # wheel-centre speed over the ground, world x
    for ax, legs in (("F", (0, 1)), ("R", (2, 3))):
        acc = []
        for leg in legs:
            st = on[:, leg]
            slip = vcx[:, leg] - w[:, 4 * leg + 3] * R_WHEEL
            fx = F[:, leg, 0]
            acc.append([100 * st.mean(), slip[st].mean() if st.any() else np.nan,
                        np.abs(slip[st]).mean() if st.any() else np.nan, np.maximum(fx, 0).mean(), np.minimum(fx, 0).mean(),
                        F[:, leg, 2].mean(), vcx[st, leg].mean() if st.any() else np.nan,
                        (w[st, 4 * leg + 3] * R_WHEEL).mean() if st.any() else np.nan])
        r[("ground", ax)] = np.nanmean(acc, axis=0)
    return r


jobs = [(lab, pol, s) for lab, pol in POL.items() for s in (0, 1, 2)]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "12"))) as ex:
    done = list(ex.map(lambda j: run(*j), jobs))
res = {}
for lab, s, out in done:
    try:
        res.setdefault(lab, []).append(read(out))
    except Exception as e:                                               # noqa: BLE001
        print("ERR", lab, s, type(e).__name__, e)
print(f"command {CMD:g}; last 6 s; mean of 3 noise seeds; stance = vertical wheel force >= {F_ON:g} N; wheel radius {R_WHEEL} m")
for lab, rs in res.items():
    g = lambda k: np.nanmean([r[k] for r in rs], axis=0)                 # noqa: E731
    print(f"\n== {lab}: body speed {float(np.mean([r['vx'] for r in rs])):.2f} m/s")
    print("motor       | |w| p99 rad/s | |tau| max  rms N m | use of limit: stance swing | time>=95 % | + power W: stance swing | absorbed W | "
          "peak W | curve allows W")
    tot_p, tot_n = 0.0, 0.0
    for ty in TYPES:
        for ax in ("F", "R"):
            v = g((ty, ax))
            tot_p += 2 * (v[6] + v[7]); tot_n += 2 * v[8]
            print(f"{ax} {ty:6s}    | {v[0]:7.1f}       | {v[1]:6.1f} {v[2]:6.1f}    | {v[3]:13.2f} {v[4]:5.2f}      | {v[5]:7.1f}    | "
                  f"{v[6]:14.1f} {v[7]:5.1f}   | {v[8]:8.1f}   | {v[9]:6.0f} | {v[10]:6.0f}")
    print(f"all 16 motors: + power {tot_p:.0f} W, absorbed {tot_n:.0f} W")
    print("ground      | stance % | slip in stance m/s (mean, |mean|) | wheel-centre speed, rim speed m/s | push N  brake N | load N")
    for ax in ("F", "R"):
        v = g(("ground", ax))
        print(f"{ax} wheels    | {v[0]:6.0f}   | {v[1]:+10.2f} {v[2]:6.2f}              | {v[6]:10.2f} {v[7]:6.2f}           | "
              f"{v[3]:6.1f} {v[4]:7.1f} | {v[5]:5.0f}")
print("S2_DONE")
