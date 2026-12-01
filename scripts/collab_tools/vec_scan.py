"""Laptop (1 Dec, team lead: "track the full vector vx vy wz as closely as possible", including vy = 0 and wz = 0 when
not asked). Full velocity-vector tracking on flat ground, local evaluator copy (measured leg curve, flipped braking,
sensor noise on), no heading hold, VS_DUR s from standing, each policy with its own deploy.yaml.
Per command (vx, vy, wz): means over seconds 3..end of forward speed, lateral speed, yaw rate; their errors; for the
straight commands also the lateral drift (m) and heading change (deg) at the end; fall / self-contact.
Usage: python vec_scan.py <label>=<folder or .pt> [...]   env VC_CMDS="vx,vy,wz ...", VC_DUR=8, VC_JOBS=3, VC_TAG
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
DEF = ("1,0,0 3,0,0 5,0,0 6.5,0,0 0,0.5,0 0,1,0 1,0.5,0 3,0.5,0 3,1,0 5,0.5,0 5,1,0 6.5,0.5,0 "
       "0,0,0.5 1,0,0.5 3,0,0.5 5,0,0.5 6.5,0,0.5 3,0.5,0.5 5,0.5,-0.5")
CMDS = [tuple(float(v) for v in c.split(",")) for c in os.environ.get("VC_CMDS", DEF).split()]
DUR = os.environ.get("VC_DUR", "8")
TAG = os.environ.get("VC_TAG", "")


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
    lab, c = job
    pol, dep = POL[lab]
    out = os.path.join(EV, "out", f"vc_{lab}{TAG}_{c[0]:g}_{c[1]:g}_{c[2]:g}".replace("-", "m"))
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", dep, "--name", "vc", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", "0", "--seed", "0", "--no-plot", "--out", out, "--cmd-vel", f"{c[0]:g}", f"{c[1]:g}", f"{c[2]:g}",
             "--duration", DUR, "--heading-hold", "off"]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return lab, c, dict(err=(r.stdout + r.stderr)[-120:].replace("\n", " "))
    z = np.load(f[0])
    me = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))["metrics"]
    t = z["t"]
    k0 = int(np.argmax((np.abs(z["cmd_vx"]) + np.abs(z["cmd_vy"]) + np.abs(z["cmd_wz"])) > 1e-3))
    tt = t[k0:] - t[k0]
    s = tt >= 3.0
    vx, vy, wz = z["vx"][k0:][s].mean(), z["vy"][k0:][s].mean(), z["wz"][k0:][s].mean()
    yaw = np.unwrap(z["yaw"][k0:])
    # lateral drift in the start heading frame
    px, py = z["px"][k0:] - z["px"][k0], z["py"][k0:] - z["py"][k0]
    h0 = yaw[0]
    lat = -np.sin(h0) * px + np.cos(h0) * py
    return lab, c, dict(vx=float(vx), vy=float(vy), wz=float(wz), drift=float(lat[-1]), head=float(np.degrees(yaw[-1] - yaw[0])),
                        fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")), h=float(z["pz"][k0:][s].mean()))


jobs = [(lab, c) for lab in POL for c in CMDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("VC_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
print(f"full velocity vector, flat, no heading hold, {DUR} s from standing, sensor noise on; speeds = mean over seconds 3..end")
for lab in POL:
    print(f"== {lab}")
    print("   command (vx vy wz)  |  vx      vy      wz    |  err vx  err vy  err wz | drift m  heading deg | height | fell self")
    E = []
    for l, c, r in res:
        if l != lab:
            continue
        if "err" in r:
            print(f"   {c} no result {r['err'][:80]}")
            continue
        e = (r["vx"] - c[0], r["vy"] - c[1], r["wz"] - c[2])
        E.append(e)
        dr = f"{r['drift']:+6.2f}  {r['head']:+7.1f}" if c[1] == 0 and c[2] == 0 else "       -        -"
        print(f"   {c[0]:+5.1f} {c[1]:+5.1f} {c[2]:+5.1f}  | {r['vx']:+5.2f}  {r['vy']:+5.2f}  {r['wz']:+5.2f} | {e[0]:+6.2f}  {e[1]:+6.2f}  {e[2]:+6.2f} | {dr} | {r['h']:.3f} | "
              f"{'FELL' if r['fell'] else 'no':4s} {'SELF' if r['selfc'] else 'no'}")
    E = np.array(E)
    if len(E):
        print(f"   RMS error: vx {np.sqrt((E[:, 0] ** 2).mean()):.3f}  vy {np.sqrt((E[:, 1] ** 2).mean()):.3f}  wz {np.sqrt((E[:, 2] ** 2).mean()):.3f}")
print("VEC_SCAN_DONE")
