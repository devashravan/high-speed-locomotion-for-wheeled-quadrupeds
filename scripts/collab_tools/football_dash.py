"""Laptop (1 Dec, the team lead: "this robo would be deployed on a football field ... test my model on a 100m dash at 6.5
commanded velocity on it"). 100 m dash at command XF_CMD (6.5) with line hold on the football-pitch heightfield of the
local evaluator copy (scripts/_track_builder.py "football"; model + sources: collab/FOOTBALL_FIELD_MODEL.md), measured
leg curve, flipped braking, sensor noise on. Grid: surface grade (largest gap under a 3 m straightedge) x wheel
sliding friction x terrain seed; plus the flat track at the same frictions.
Usage: python football_dash.py <label>=<folder with final.pt + deploy.yaml> [...]
  env XF_GRADES="0 10 20 35" (mm, 0 = flat track), XF_MUS="0.8 0.5 0.35 0.2", XF_TSEEDS="0 1", XF_NSEEDS="0", XF_JOBS=2,
      XF_CMD=6.5, XF_DELAY=0, XF_TAG=""
"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
G = [float(v) for v in os.environ.get("XF_GRADES", "0 10 20 35").split()]
MU = os.environ.get("XF_MUS", "0.8 0.5 0.35 0.2").split()
TS = os.environ.get("XF_TSEEDS", "0 1").split()
NS = os.environ.get("XF_NSEEDS", "0").split()
CMD, DELAY, TAG = os.environ.get("XF_CMD", "6.5"), os.environ.get("XF_DELAY", "0"), os.environ.get("XF_TAG", "")


def run(job):
    lab, g, mu, ts, ns = job
    d = POL[lab]
    out = os.path.join(EV, "out", f"fb_{lab}{TAG}_g{g:g}_mu{mu}_t{ts}_n{ns}_c{CMD}_d{DELAY}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(d, "final.pt"),
             "--deploy-cfg", os.path.join(d, "deploy.yaml"), "--name", "fb", "--leg-curve", "measured", "--obs-noise", "1",
             "--noise-seed", ns, "--seed", ts, "--latency-ms", DELAY, "--no-plot", "--out", out, "--friction", mu,
             "--cmd-vel", CMD, "0", "0", "--distance", "100", "--heading-hold", "line"]
        if g > 0:
            a += ["--terrain", "football", "--terrain-height", f"{g / 1000:g}"]
        subprocess.run(a, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1",
                                       "OMP_NUM_THREADS": "2"}, capture_output=True)
    try:
        j = json.load(open(os.path.join(out, "metrics.json")))
    except OSError:
        return job, None
    m = j["metrics"]
    z = None
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    extra = {}
    if f:
        z = np.load(f[0])
        k0 = int(np.argmax(z["cmd_vx"] > 0.1))
        vx = z["vx"][k0:]
        extra["vx_p10"] = float(np.percentile(vx[len(vx) // 2:], 10))
        for key, nm in (("roll", "roll_max"), ("pitch", "pitch_max")):
            if key in z.files:
                extra[nm] = float(np.degrees(np.abs(z[key][k0:]).max()))
        if "jvel" in z.files:
            extra["wheel_max"] = float(np.abs(z["jvel"][k0:][:, [3, 7, 11, 15]]).max())
    return job, {**m, **extra}


jobs = [(lab, g, mu, ts, ns) for lab in POL for g in G for mu in MU for ts in (TS if g > 0 else TS[:1]) for ns in NS]
res = {}
with cf.ThreadPoolExecutor(int(os.environ.get("XF_JOBS", "2"))) as ex:
    for job, m in ex.map(run, jobs):
        res[job] = m
print(f"100 m dash at command {CMD}, delay {DELAY} ms, line hold; mean over terrain seeds {TS} x noise seeds {NS}")
print("model   surface (3 m straightedge)  mu   | finished  100 m s   peak   held  | falls  self  body-contact runs | left track | wheel max rad/s")
for lab in POL:
    for g in G:
        for mu in MU:
            ms = [res[k] for k in res if k[0] == lab and k[1] == g and k[2] == mu and res[k] is not None]
            if not ms:
                continue
            fin = [m for m in ms if m.get("completed")]
            a = lambda key, src=ms: float(np.mean([m[key] for m in src if m.get(key) is not None])) if any(m.get(key) is not None for m in src) else float("nan")
            surf = "flat track" if g == 0 else f"football {g:g} mm"
            print(f"{lab:7s} {surf:26s} {mu:5s}| {len(fin)}/{len(ms)}      {a('dash_time_s', fin) if fin else float('nan'):6.2f}  {a('vx_peak'):6.2f} {a('vx_held'):6.2f} |"
                  f"  {sum(bool(m.get('fell')) for m in ms)}      {sum(bool(m.get('self_collision')) for m in ms)}      {sum(bool(m.get('body_contact')) for m in ms)}"
                  f"            |   {sum((m.get('off_track_frac') or 0) > 0 for m in ms)}        | {a('wheel_max'):5.1f}")
print("FOOTBALL_DONE")
