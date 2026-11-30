"""Laptop (1 Dec, the team lead: "it doesnt track pure vy ... we need to track vy in commanded range of -1 to 1"): which of the
policies we have moves sideways at all? Pure lateral command on flat ground, local evaluator copy (measured leg curve,
flipped braking, sensor noise on), VS_DUR seconds from standing, each policy with its OWN deploy.yaml.
Per run: mean lateral speed over the last 60 % of the run, peak, forward and yaw drift, fall / self-contact.
Usage: python vy_scan.py <label>=<folder or .pt> [...]    env VS_CMDS="0.25 0.5 1.0", VS_DUR=8, VS_JOBS=3
  a folder is searched for the policy (final.pt, *_jit.pt, model_jit.pt, policy.pt) and deploy.yaml (also params/). """
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
CMDS = os.environ.get("VS_CMDS", "0.25 0.5 1.0").split()
DUR = os.environ.get("VS_DUR", "8")


def find(path):
    if os.path.isfile(path):
        d = os.path.dirname(path)
        pol = path
    else:
        d = path
        cand = []
        for pat in ("final.pt", "*_jit.pt", "model_jit.pt", "policy.pt", "exported/*.pt", "*.pt"):
            cand += sorted(glob.glob(os.path.join(d, pat)))
        cand = [c for c in cand if "weights" not in os.path.basename(c)]
        pol = cand[0] if cand else None
    dep = None
    for p in (os.path.join(d, "deploy.yaml"), os.path.join(d, "params", "deploy.yaml")):
        if os.path.isfile(p):
            dep = p
            break
    return pol, dep


POL = {}
for a in sys.argv[1:]:
    lab, path = a.split("=", 1)
    POL[lab] = find(path)


def run(job):
    lab, c = job
    pol, dep = POL[lab]
    if not pol or not dep:
        return lab, c, dict(err=f"policy {pol} deploy {dep}")
    out = os.path.join(EV, "out", f"vs_{lab}_{c}".replace("-", "m"))
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", dep, "--name", "vy", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", "0", "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", "0", c, "0", "--duration", DUR]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return lab, c, dict(err=(r.stdout + r.stderr)[-160:].replace("\n", " "))
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    t = z["t"]
    k0 = int(np.argmax(np.abs(z["cmd_vy"]) > 1e-3))
    tt = t[k0:] - t[k0]
    late = tt >= 0.4 * tt[-1]
    vy = z["vy"][k0:]
    return lab, c, dict(vy=float(vy[late].mean()), pk=float(vy.max()), vx=float(z["vx"][k0:][late].mean()), wz=float(z["wz"][k0:][late].mean()),
                        h=float(z["pz"][k0:][late].mean()), fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")), dur=float(tt[-1]),
                        cmd=float(np.abs(z["cmd_vy"]).max()))


jobs = [(lab, c) for lab in POL for c in CMDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("VS_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
print(f"pure lateral command on flat, {DUR} s from standing, sensor noise on; mean = last 60 % of the run")
print("policy          | " + " | ".join(f"vy cmd {c:>4s}: mean  peak  (vx, yaw drift)" for c in CMDS) + " | fell / self-contact")
for lab in POL:
    cells, bad = [], []
    for l, c, r in res:
        if l != lab:
            continue
        if "err" in r:
            cells.append(f"no result ({r['err'][:40]})")
            continue
        cells.append(f"        {r['vy']:+5.2f} {r['pk']:+5.2f}  ({r['vx']:+5.2f}, {r['wz']:+5.2f})" + ("" if abs(r["cmd"] - abs(float(c))) < 1e-3 else f" [cmd clipped to {r['cmd']:.2f}]"))
        if r["fell"] or r["selfc"]:
            bad.append(f"{c}: {'fell' if r['fell'] else ''}{' self' if r['selfc'] else ''}")
    print(f"{lab:15s} | " + " | ".join(cells) + " | " + ("; ".join(bad) if bad else "none"))
print("VY_SCAN_DONE")
