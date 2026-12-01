"""Mars side (30 Nov, no training): WHERE and HOW does a policy fail on a terrain under the flipped braking law?
Single scenario runs with the time series on (the evaluator does not stop at a self-contact). Per run: first self-contact
(time, progress, which 10 m segment of the track, trunk speed there, speed 1 s before), total self-contact time, shake Q
(largest |roll rate| + |pitch rate| over 6 steps) in the second before, mean speed of the run, fell or not.
Usage (~/claude_stab): fx.py <out_dir> <terrain spec> <label>=<jit> [...]
  terrain spec e.g. "mixed" / "blocks:0.10" / "uneven:0.08" ; env XT_FX_TSEEDS "0 1 2", XT_FX_NSEEDS "0 1", XT_FX_CMD 7"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
EV, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
TER = sys.argv[2]
POL = dict(a.split("=", 1) for a in sys.argv[3:])
TS = os.environ.get("XT_FX_TSEEDS", "0 1 2").split()
NS = os.environ.get("XT_FX_NSEEDS", "0 1").split()
CMD = os.environ.get("XT_FX_CMD", "7")
KINDS = ("uneven", "bars", "blocks", "step")
if TER == "mixed":
    TARGS = ["--terrain", "uneven", "bars", "blocks", "step"]
else:
    k, hgt = TER.split(":")
    TARGS = ["--terrain", k, "--terrain-height", hgt]


def run(lab, pol, ts, ns):
    out = os.path.join(OUT, lab, f"t{ts}_n{ns}")
    os.makedirs(out, exist_ok=True)
    a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "fx", "--out", out, "--leg-curve", "measured",
         "--no-plot", "--seed", ts, "--obs-noise", "1", "--noise-seed", ns, "--heading-hold", "line", "--latency-ms", "0",
         "--cmd-vel", CMD, "0", "0", "--distance", "100"] + TARGS
    env = {**os.environ, "PYTHONPATH": EV, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "PYTHONUTF8": "1", "XT_LEG_BRAKE": "mirror"}
    with open(out + ".log", "w") as lg:
        subprocess.run(a, cwd=EV, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, ts, ns, out


jobs = [(lab, pol, ts, ns) for lab, pol in POL.items() for ts in TS for ns in NS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("XT_JOBS", "6"))) as ex:
    res = list(ex.map(lambda j: run(*j), jobs))
print(f"terrain {TER}, command {CMD}, flipped braking. seg = 10 m segment kind at the first self-contact (mixed: uneven, bars, blocks, step repeating from x = 3 m)")
print("label    tseed nseed | result          | first self-contact: t s, x m, seg, v there, v 1 s before, Q before | self-contact total s | v mean | max v")
for lab, ts, ns, out in res:
    f = os.path.join(out, "timeseries.npz")
    if not os.path.exists(f):
        print(f"{lab:8s} {ts:>4s} {ns:>4s} | no time series")
        continue
    z = np.load(f)
    t, vx, pr = z["t"], z["vx"], z["progress"]
    dt = float(np.median(np.diff(t)))
    sc = z["self_contacts"] if "self_contacts" in z.files else np.zeros_like(t)
    rr = np.abs(np.diff(z["roll"], prepend=z["roll"][0])) / dt
    pp = np.abs(np.diff(z["pitch"], prepend=z["pitch"][0])) / dt
    s = rr + pp
    q = np.array([s[max(0, i - 5):i + 1].max() for i in range(len(s))])
    fell = False
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))
        fell = bool(m.get("fell", False))
    except Exception:
        pass
    hit = np.nonzero(sc > 0)[0]
    resu = ("fell " if fell else "") + ("self-contact" if len(hit) else ("ok" if not fell else ""))
    if len(hit):
        i = int(hit[0])
        x = float(pr[i])
        seg = "runup" if x < 3.0 else (KINDS[int((x - 3.0) // 10.0) % 4] if TER == "mixed" else TER.split(":")[0])
        j = max(0, i - int(1.0 / dt))
        first = f"{t[i]:5.2f} {x:6.1f} {seg:6s} {vx[i]:5.2f} {vx[j]:5.2f} {q[max(0, i - int(1.0 / dt)):i + 1].max():5.1f}"
    else:
        first = "-"
    print(f"{lab:8s} {ts:>4s} {ns:>4s} | {resu:15s} | {first:42s} | {float(sc.sum() * dt):5.2f} | {vx.mean():5.2f} | {vx.max():5.2f}")
