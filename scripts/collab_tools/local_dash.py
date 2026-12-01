"""Laptop (30 Nov, no training): quick flat 100 m dashes of wrapper variants on the local evaluator copy
(D:\inter iit\rith-eval-local, same numbers as Mars), measured leg curve + flipped braking. A pre-screen only:
few seeds; anything interesting goes to Mars for 12 / 36 seeds.
Usage: python local_dash.py <base jit> <label>@<pwrap spec> [...]    env LD_SEEDS="0 1", LD_JOBS=2, LD_DELAY="0"
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
TOOLS = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1]
VAR = [a.split("@", 1) for a in sys.argv[2:]]
SEEDS = os.environ.get("LD_SEEDS", "0 1").split()
DELAYS = os.environ.get("LD_DELAY", "0").split()
WD = os.path.join(EV, "out", "ld_wrapped")
os.makedirs(WD, exist_ok=True)
POL = {}
for lab, spec in VAR:
    if spec in ("", "id"):
        POL[lab] = BASE
        continue
    dst = os.path.join(WD, lab + ".pt")
    r = subprocess.run([PY, "-W", "ignore", os.path.join(TOOLS, "pwrap.py"), BASE, dst, spec], capture_output=True, text=True)
    if r.returncode != 0:
        print("BUILD FAILED", lab, r.stderr[-300:])
        sys.exit(1)
    POL[lab] = dst


def run(job):
    lab, pol, seed, lat = job
    out = os.path.join(EV, "out", f"ld_{lab}_s{seed}_l{lat}")
    a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "dash",
         "--leg-curve", "measured", "--obs-noise", "1", "--noise-seed", seed, "--seed", "0", "--no-plot", "--out", out,
         "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--latency-ms", lat]
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
    r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    d = dict(lab=lab, seed=seed, lat=lat)
    try:
        sub = [x for x in os.listdir(out)]
        base = out if "metrics.json" in sub else os.path.join(out, sub[0])
        m = json.load(open(os.path.join(base, "metrics.json")))["metrics"]
        z = np.load(os.path.join(base, "timeseries.npz"))
        t, pr = z["t"], z["progress"]
        i25, i100 = int(np.argmax(pr >= 25.0)), int(np.argmax(pr >= 100.0))
        t25 = t[i25 - 1] + (25.0 - pr[i25 - 1]) / (pr[i25] - pr[i25 - 1]) * (t[i25] - t[i25 - 1])
        t100 = t[i100 - 1] + (100.0 - pr[i100 - 1]) / (pr[i100] - pr[i100 - 1]) * (t[i100] - t[i100 - 1])
        d.update(peak=m.get("vx_peak"), held=m.get("vx_held"), time=m.get("dash_time_s"), cruise=75.0 / (t100 - t25),
                 load99=float(np.percentile(z["grf_foot_max"][i25:i100], 99)), pitch=float(np.degrees(z["pitch"][i25:i100].mean())),
                 fell=m.get("fell"), selfc=m.get("self_collision"), wmax=float(np.abs(z["jvel"][i25:i100][:, 3::4]).max()),
                 ripple=float(z["vx"][i25:i100].std()))
        # launch dip (largest nose-down pitch before 25 m) and a planar same-side axle distance (thigh 0.250 m,
        # knee to axle 0.2209 m, hips +-0.2235 m): a relative measure, about 5 mm above the 3D one of d1_meas.py
        q = z["jpos"]
        def _ax(th, kn, hx):
            return hx - 0.250 * np.sin(th) - 0.2209 * np.sin(th + kn), -0.250 * np.cos(th) - 0.2209 * np.cos(th + kn)
        g = []
        for f0, r0 in ((0, 8), (4, 12)):
            xf, zf = _ax(q[:, f0 + 1], q[:, f0 + 2], 0.2235)
            xr, zr = _ax(q[:, r0 + 1], q[:, r0 + 2], -0.2235)
            g.append(np.hypot(xf - xr, zf - zr))
        g = 1000.0 * np.minimum(g[0], g[1])
        k1 = int(np.argmax(t >= t[0] + 1.0))
        d.update(dip=float(np.degrees(z["pitch"][k1:i25]).max()), gap=float(g[k1:i100].min()), gap_s=float(g[i25:i100].min()))
    except Exception as e:                                           # noqa: BLE001
        d["err"] = f"{type(e).__name__} {str(e)[:80]} | {r.stdout[-150:]} {r.stderr[-150:]}"
    return d


jobs = [(lab, pol, s, lat) for lat in DELAYS for lab, pol in POL.items() for s in SEEDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("LD_JOBS", "2"))) as ex:
    res = list(ex.map(run, jobs))
for lat in DELAYS:
    for lab in POL:
        rs = [r for r in res if r["lab"] == lab and r["lat"] == lat]
        ok = [r for r in rs if "err" not in r]
        if not ok:
            print(f"{lab:8s} delay {lat}: no result", rs[0].get("err", "")[:200] if rs else "")
            continue
        mean = lambda k: float(np.mean([r[k] for r in ok if r.get(k) is not None]))  # noqa: E731
        print(f"{lab:8s} delay {lat:>2s} | cruise {mean('cruise'):.3f} | peak {mean('peak'):.3f} | held {mean('held'):.3f} | 100 m {mean('time'):.2f} s | "
              f"pitch {mean('pitch'):+.1f} | tyre load p99 {mean('load99'):.0f} N | ripple {mean('ripple'):.3f} | wheel max {max(r['wmax'] for r in ok):.1f} | "
              f"dip {mean('dip'):.1f} | planar gap min {min(r['gap'] for r in ok):.0f} (sprint {min(r['gap_s'] for r in ok):.0f}) mm | "
              f"fell {sum(bool(r['fell']) for r in ok)} self {sum(bool(r['selfc']) for r in ok)} | n {len(ok)}")
print("LOCAL_DASH_DONE")
