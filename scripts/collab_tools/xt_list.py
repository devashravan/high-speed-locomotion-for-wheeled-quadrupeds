"""Laptop (30 Nov evening): the list xTerra's written feedback describes (collab/XTERRA_FEEDBACK_30NOV.md), run on the
local evaluator copy (measured leg curve, flipped braking). One command per run from standing, XL_DUR seconds:
  flat      vx 1..7, vx -1, vy +-0.5, yaw +-1
  15 / 25   the same commands on an endless incline that rises along the commanded travel direction (gravity tilted
            in the simulator and in the observed gravity: env XT_SLOPE_TILT in the local evaluator copy)
  payload   10 kg at (+5, +5, +10 cm) in the base frame, flat
Per run: PEAK speed along the commanded axis (what xTerra quotes), mean over the last 40 % of the run, time to 90 % of
that mean, smallest clearance between bodies (the evaluator's min_clearance_m) and its pair, fall / self-contact.
s3d in xTerra's own test, for calibration: flat peaks 0.9 1.9 2.8 3.5 4.8 5.85 6.03, reverse -0.36, lateral 0.06;
15 deg: +7 -> 3.53, -1 -> -0.20; 25 deg: +7 -> 0.80, -1 -> -0.03; payload 6 / 7 -> 5.19 / 5.54; clearance 0.063 flat,
0.044 on 15 deg, 0.051 on 25 deg, 0.056 with payload (all at +7).
Usage: python xt_list.py <label>=<jit> [...]   env XL_SETS="flat s15 s25 pay", XL_DUR=10, XL_NOISE=0, XL_JOBS=3,
       XL_DELAY=0, XL_CMDS (overrides the command list of every set: "7,0,0 -1,0,0"), XL_TAG, XL_MU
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
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
SETS = os.environ.get("XL_SETS", "flat s15 s25 pay").split()
DUR = os.environ.get("XL_DUR", "10")
NOISE = os.environ.get("XL_NOISE", "0")
LAT = os.environ.get("XL_DELAY", "0")
TAG = os.environ.get("XL_TAG", "")
MU = os.environ.get("XL_MU", "")
FULL = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (6, 0, 0), (7, 0, 0), (-1, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0, 0, 1), (0, 0, -1)]
CMD = {"flat": FULL, "s15": FULL, "s25": FULL, "pay": [(1, 0, 0), (4, 0, 0), (6, 0, 0), (7, 0, 0), (-1, 0, 0), (0, 0.5, 0), (0, 0, 1)]}
if os.environ.get("XL_CMDS"):
    one = [tuple(float(v) for v in c.split(",")) for c in os.environ["XL_CMDS"].split()]
    CMD = {k: one for k in CMD}
TILT = {"flat": "0", "s15": "15", "s25": "25", "pay": "0"}
NAME = {"flat": "flat", "s15": "15 deg", "s25": "25 deg", "pay": "payload"}


def run(job):
    lab, pol, st, c = job
    out = os.path.join(EV, "out", f"xl_{lab}{TAG}_{st}_{c[0]:g}_{c[1]:g}_{c[2]:g}_n{NOISE}_l{LAT}".replace("-", "m"))
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "xl", "--leg-curve", "measured",
             "--obs-noise", NOISE, "--noise-seed", "0", "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", f"{c[0]:g}", f"{c[1]:g}", f"{c[2]:g}",
             "--duration", DUR, "--latency-ms", LAT]
        if st == "pay":
            a += ["--payload-kg", "10", "--payload-pos", "0.05", "0.05", "0.10"]
        if MU:
            a += ["--friction", MU]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2", "XT_SLOPE_TILT": TILT[st]}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return lab, st, c, dict(err=(r.stderr or r.stdout)[-300:])
    z = np.load(f[0])
    mj = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))
    me = mj["metrics"]
    t = z["t"]
    key, sgn = ("vx", np.sign(c[0])) if c[0] else (("vy", np.sign(c[1])) if c[1] else ("wz", np.sign(c[2])))
    cm = z["cmd_" + key]
    k0 = int(np.argmax(np.abs(cm) > 1e-3))
    v = sgn * z[key][k0:]
    tt = t[k0:] - t[k0]
    late = tt >= 0.6 * tt[-1]
    mean = float(v[late].mean())
    n = 10
    vs = np.convolve(v, np.ones(n) / n, mode="same")
    k90 = np.nonzero(vs >= 0.9 * mean)[0] if mean > 0 else []
    pair = mj.get("contacts", {}).get("min_clearance_pair")
    return lab, st, c, dict(peak=sgn * float(v.max()), mean=sgn * mean, t90=float(tt[k90[0]]) if len(k90) else np.nan, clr=me.get("min_clearance_m"),
                            pair="-".join(pair) if isinstance(pair, (list, tuple)) else str(pair), fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")),
                            dur=float(tt[-1]), vx=float(z["vx"][k0:][late].mean()), vy=float(z["vy"][k0:][late].mean()), wz=float(z["wz"][k0:][late].mean()),
                            pitch=float(np.degrees(z["pitch"][k0:][late]).mean()), cause=str(me.get("fall_cause")))


jobs = [(lab, pol, st, c) for lab, pol in POL.items() for st in SETS for c in CMD[st]]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("XL_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
print(f"xTerra's list on the local evaluator: {DUR} s per command from standing, sensor noise {NOISE}, delay {LAT} ms, friction {MU or '0.8'}; "
      f"peak = largest speed along the commanded axis, mean = last 40 % of the run")
for lab in POL:
    for st in SETS:
        print(f"== {lab} | {NAME[st]}")
        print("   command (vx vy yaw)   peak     mean    t90 s   clearance mm (pair)                     fell  self | other axes vx / vy / yaw, pitch deg")
        for l, s, c, r in res:
            if l != lab or s != st:
                continue
            cs = f"{c[0]:+5.1f} {c[1]:+5.1f} {c[2]:+5.1f}"
            if "err" in r:
                print(f"   {cs}     no result: {r['err'][-120:]!r}")
                continue
            clr = f"{1000 * r['clr']:6.1f}" if r["clr"] is not None and r["clr"] == r["clr"] else "   nan"
            print(f"   {cs}   {r['peak']:+7.3f}  {r['mean']:+7.3f}  {r['t90']:5.2f}   {clr} ({r['pair'][:32]:32s})  {'FELL ' + r['cause'] if r['fell'] else 'no':5s} "
                  f"{'SELF' if r['selfc'] else 'no':4s} | {r['vx']:+6.2f} / {r['vy']:+5.2f} / {r['wz']:+5.2f}, {r['pitch']:+5.1f}" + ("" if r["dur"] > float(DUR) - 0.3 else f"  (ended at {r['dur']:.1f} s)"))
print("XT_LIST_DONE")
