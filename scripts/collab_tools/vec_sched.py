"""Laptop (1 Dec): command SWITCHES of the vector teacher. Each case is a schedule of commands (steps, no ramp) on flat
ground, local evaluator copy (measured leg curve, flipped braking, sensor noise on), no heading hold.
Per segment (from 1.5 s after its switch to its end): mean vx / vy / yaw rate; over the whole run: fall / self-contact,
largest |roll| and |pitch| (deg), largest nose-down pitch within 1.5 s after a switch, lowest trunk height.
Usage: python vec_sched.py <label>=<folder or .pt> [...]   env VS_DELAY="0 20" (ms), VS_SEEDS="0", VS_JOBS=3, VS_CASES="a b ..."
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
CASES = {
    "a": ("0:5,0,0 4:5,0,0.5 9:5,0,0", 13),                      # trot -> turn -> trot
    "b": ("0:3,0,0 4:3,0,0.5 9:3,0,0", 13),                      # rolling -> carried turn -> rolling
    "c": ("0:3,0,0 4:3,0.5,0 9:3,0,0", 13),                      # rolling -> carried side step -> rolling
    "d": ("0:6.5,0,0 6:6.5,0,0.5 11:6.5,0,0", 16),               # sprint -> hard turn -> sprint
    "e": ("0:5,0,0 4:5,0.5,0 9:5,0,0", 13),                      # trot -> sideways -> trot
    "f": ("0:5,0,0.5 5:5,0,-0.5 10:2,0,-0.5 14:2,0.5,0", 18),    # turn reversal, then down into the carried range
    "g": ("0:0,0,0.5 4:3,0,0.5 9:5,0,0.5 14:0,0,0", 18),         # speeding up while turning, then stop
    "h": ("0:6.5,0.5,0 6:3,0.5,0 11:0,0.5,0", 15),               # sideways held while slowing from the sprint to standing
    "i": ("0:3,0,1 5:3,0,-1 10:0,0,0", 13),                      # hard carried turn, reversal, stop
    "j": ("0:6.5,0,0 6:6.5,0,1 9:0,0,0", 13),                    # sprint -> hardest turn -> stop
}
SEL = os.environ.get("VS_CASES", " ".join(CASES)).split()
DELAYS = os.environ.get("VS_DELAY", "0").split()
SEEDS = os.environ.get("VS_SEEDS", "0").split()


def find(path):
    if os.path.isfile(path):
        dd, pol = os.path.dirname(path), path
    else:
        dd = path
        cand = sorted(glob.glob(os.path.join(dd, "final.pt"))) + sorted(glob.glob(os.path.join(dd, "*_jit.pt")))
        pol = cand[0] if cand else None
    dep = next((p for p in (os.path.join(dd, "deploy.yaml"), os.path.join(dd, "params", "deploy.yaml")) if os.path.isfile(p)), None)
    return pol, dep


POL = {a.split("=", 1)[0]: find(a.split("=", 1)[1]) for a in sys.argv[1:]}


def run(job):
    lab, case, dl, sd = job
    pol, dep = POL[lab]
    sched, dur = CASES[case]
    out = os.path.join(EV, "out", f"vsch_{lab}_{case}_d{dl}_s{sd}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", dep, "--name", "vs", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", sd, "--seed", sd, "--no-plot", "--out", out, "--cmd-schedule", *sched.split(),
             "--duration", str(dur), "--heading-hold", "off", "--latency-ms", dl]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return job, dict(err=(r.stdout + r.stderr)[-160:].replace("\n", " "))
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    t = z["t"]
    keys = [(float(k.split(":")[0]), k.split(":")[1]) for k in sched.split()]
    k0 = int(np.argmax((np.abs(z["cmd_vx"]) + np.abs(z["cmd_vy"]) + np.abs(z["cmd_wz"])) > 1e-3)) if keys[0][1] != "0,0,0" else 0
    t0 = t[k0] - keys[0][0]
    segs, dips = [], []
    pitch = np.degrees(z["pitch"])
    for i, (ts, c) in enumerate(keys):
        te = keys[i + 1][0] if i + 1 < len(keys) else float(dur)
        s = (t - t0 >= ts + 1.5) & (t - t0 < te)
        if s.any():
            segs.append((c, float(z["vx"][s].mean()), float(z["vy"][s].mean()), float(z["wz"][s].mean())))
        w = (t - t0 >= ts) & (t - t0 < ts + 1.5)
        if w.any():
            dips.append(float(pitch[w].max()))
    return job, dict(segs=segs, fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")), roll=float(np.degrees(np.abs(z["roll"])).max()),
                     pitch=float(np.abs(pitch).max()), dip=max(dips) if dips else 0.0, hmin=float(z["pz"][k0 + 25:].min()) if len(t) > k0 + 25 else 0.0)


jobs = [(lab, c, d, s) for lab in POL for c in SEL for d in DELAYS for s in SEEDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("VS_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
print("command switches (steps), flat, no heading hold, sensor noise on; per segment the means from 1.5 s after its switch")
print("case delay seed | segments: command -> vx vy wz | fell self | max |roll| |pitch| deg, largest nose-down within 1.5 s of a switch, lowest height m")
for lab in POL:
    print(f"== {lab}")
    for (l, c, d, s), r in res:
        if l != lab:
            continue
        if "err" in r:
            print(f"  {c} {d:>2} ms s{s} | no result: {r['err'][:100]}")
            continue
        sg = "  ".join(f"({cc}) -> {vx:+.2f} {vy:+.2f} {wz:+.2f}" for cc, vx, vy, wz in r["segs"])
        print(f"  {c} {d:>2} ms s{s} | {sg} | {'FELL' if r['fell'] else 'no':4s} {'SELF' if r['selfc'] else 'no':4s} | "
              f"{r['roll']:4.1f} {r['pitch']:4.1f} {r['dip']:+5.1f} {r['hmin']:.3f}")
print("VEC_SCHED_DONE")
