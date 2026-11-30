"""Laptop (30 Nov evening, the team lead: "low speed tracking"): the command-to-speed map of a policy on flat ground.
Local evaluator copy, measured leg curve, flipped braking, sensor noise on. One 8 s run per forward command from
standing; "speed" = mean trunk forward speed over seconds 3-8, "t90" = time after the command until the speed first
reaches 90 % of that mean (how fast it gets there), plus trunk height and pitch.
Usage: python track_map.py <label>=<jit> [...]   env TM_CMDS="0.25 0.5 ...", TM_JOBS=3, TM_WZ="0" (yaw command added)
Writes track_map_<label>.txt (command, speed) for cmdmap.py.
"""
import concurrent.futures as cf
import glob
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
CMDS = os.environ.get("TM_CMDS", "-1 -0.75 -0.5 -0.25 0.1 0.2 0.3 0.4 0.5 0.6 0.75 1 1.25 1.5 2 2.5 3 3.5 4 4.5 5").split()
WZ = os.environ.get("TM_WZ", "0")
TAG = os.environ.get("TM_TAG", "")
MU, LAT, SEED = os.environ.get("TM_MU", ""), os.environ.get("TM_DELAY", "0"), os.environ.get("TM_SEED", "0")


def run(job):
    lab, pol, c = job
    out = os.path.join(EV, "out", f"tm_{lab}{TAG}_{c}_{WZ}".replace("-", "m"))
    a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "trk", "--leg-curve", "measured",
         "--obs-noise", "1", "--noise-seed", SEED, "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", c, "0", WZ, "--duration", "8", "--latency-ms", LAT]
    if MU:
        a += ["--friction", MU]
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
    subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        return lab, c, None
    z = np.load(f[0])
    t, vx = z["t"], z["vx"]
    k0 = int(np.argmax(np.abs(z["cmd_vx"]) > 1e-3)) if float(c) != 0 else 0
    t = t - t[k0]
    s = (t >= 3.0)
    v = float(vx[s].mean())
    n = 10
    vs = np.convolve(vx, np.ones(n) / n, mode="same")
    k90 = np.nonzero((np.sign(v) * vs[k0:]) >= 0.9 * abs(v))[0]
    return lab, c, dict(v=v, sd=float(vx[s].std()), t90=float(t[k0 + k90[0]]) if len(k90) else np.nan, h=float(z["pz"][s].mean()),
                        pitch=float(np.degrees(z["pitch"][s]).mean()), wz=float(z["wz"][s].mean()), vy=float(z["vy"][s].mean()))


jobs = [(lab, pol, c) for lab, pol in POL.items() for c in CMDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("TM_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
for lab in POL:
    rows = [(float(c), r) for l, c, r in res if l == lab and r is not None]
    print(f"== {lab}: flat, 8 s per command, yaw command {WZ}, friction {MU or '0.8'}, delay {LAT} ms, noise seed {SEED}; speed = mean of seconds 3-8")
    print("   command   speed    error   error %   wobble sd   t90 s   height   pitch deg   yaw rate")
    err = []
    with open(f"track_map_{lab}{TAG}.txt", "w") as fo:
        for c, r in rows:
            e = r["v"] - c
            err.append(e)
            print(f"   {c:+6.2f}   {r['v']:+6.3f}   {e:+6.3f}   {100 * e / c if c else 0:+6.0f} %   {r['sd']:8.3f}   {r['t90']:5.2f}   {r['h']:.3f}   {r['pitch']:+7.1f}   {r['wz']:+7.3f}")
            fo.write(f"{c} {r['v']}\n")
    e = np.array(err)
    c = np.array([c for c, _ in rows])
    lo = np.abs(c) <= 2.0
    print(f"   RMS error: all {np.sqrt((e ** 2).mean()):.3f} m/s; commands within +-2 m/s {np.sqrt((e[lo] ** 2).mean()):.3f} m/s; largest {np.abs(e).max():.3f} m/s")
print("TRACK_MAP_DONE")
