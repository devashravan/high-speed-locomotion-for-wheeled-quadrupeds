"""Braking test (ChatGPT Round 83): command v0 in {2, 3, 4, 5, 5.5} for 6 s (after a 1 s stand), then 0 for 6 s; judge-style
evaluator, measured law, obs-noise 1, noise seeds 0-1, line hold. Measured FROM THE STOP COMMAND: speed at the command
change, time to |v| < 1 m/s, time to |v| < 0.1 m/s held 0.5 s, distance travelled, peak deceleration (0.1 s smoothed),
pitch peak, falls, self-contact. Usage (Mars): brake_test.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
V0S = (2.0, 3.0, 4.0, 5.0, 5.5)


def run(lab, pol, v0, ns):
    out = os.path.join(OUT, f"{lab}_b{v0}_n{ns}".replace(".", "p"))
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "brake", "--leg-curve", "measured", "--no-plot",
               "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--heading-hold", "line", "--settle-s", "1",
               "--ramp-s", "0", "--cmd-schedule", f"0:{v0},0,0", "6:0,0,0", "--duration", "12", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return lab, v0, None
    t, c, vx = z["t"], z["cmd_vx"], z["vx"]
    on = np.nonzero(c > 0.1)[0]
    after = np.nonzero((c < 0.05) & (np.arange(len(c)) > on[0]))[0]
    k0 = after[0]
    t0, dt = t[k0], float(np.median(np.diff(t)))
    sp = np.hypot(np.gradient(z["px"], t), np.gradient(z["py"], t))
    below1 = np.nonzero((t >= t0) & (np.abs(vx) < 1.0))[0]
    n05 = int(round(0.5 / dt))
    still = np.abs(vx) < 0.1
    run_ = np.convolve(still.astype(int), np.ones(n05, int), "valid") >= n05
    k_st = np.nonzero(run_ & (np.arange(len(run_)) >= k0))[0]
    vs = np.convolve(vx, np.ones(5) / 5, "same")
    dec = -np.gradient(vs, t)
    return lab, v0, dict(v_at=float(vx[k0]), t1=float(t[below1[0]] - t0) if len(below1) else np.nan,
                         t01=float(t[k_st[0]] - t0) if len(k_st) else np.nan,
                         dist=float(np.trapezoid(sp[k0:], t[k0:])) if len(k_st) == 0 else float(np.trapezoid(sp[k0:k_st[0]], t[k0:k_st[0]])),
                         dec_peak=float(dec[k0:].max() / 9.81), pitch=float(np.degrees(np.abs(z["pitch"][k0:]).max())),
                         fell=bool(m["fell"]), self=bool(m["self_collision"]))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(6) as ex:
    done = [f.result() for f in [ex.submit(run, lab, pol, v, ns) for lab, pol in POL.items() for v in V0S for ns in (0, 1)]]
res = {}
for lab, v0, r in done:
    if r:
        res.setdefault(lab, {}).setdefault(v0, []).append(r)
for lab, g in res.items():
    print(f"== {lab}  (from the stop command)")
    for v0 in V0S:
        rows = g.get(v0, [])
        f = lambda k: np.nanmean([r[k] for r in rows])     # noqa: E731
        print(f"  cmd {v0:.1f} -> 0: v at stop {f('v_at'):.2f}, t<1 m/s {f('t1'):.2f} s, t still {f('t01'):.2f} s, "
              f"distance {f('dist'):.2f} m, peak decel {f('dec_peak'):.2f} g, |pitch| peak {f('pitch'):.1f} deg, "
              f"falls {sum(r['fell'] for r in rows)}, self {sum(r['self'] for r in rows)} (n={len(rows)})")
