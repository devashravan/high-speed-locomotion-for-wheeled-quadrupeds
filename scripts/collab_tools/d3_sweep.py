"""Objective D step 1c (27 Nov, the team lead: "check undershoot and overshoot over the whole sweep vx -1 to +7"; turns
must be stable: no tuck, wheel separation kept, no joint beyond its range; at high vx + yaw 1 it must stay stable).
Judge-style evaluator, measured law, obs noise 1, --seed 0, noise seeds 0-2. New runs go to <out>/<label>/<case>__s<n>
(the layout of d1_meas.py, so posture_audit.py reads them and the turn runs of d1_meas are analysed here too).
  V  speed sweep from standing, 12 s: vx -1 -0.75 -0.5 -0.25 0.25 0.5 0.75 1 1.5 2 2.5 3 3.5 4 4.5 5 5.5 6 6.5 7
     at 0 and 20 ms action delay (heading hold: line forward, off in reverse)
  Z  hard turns, 10 s, heading hold off: (vx, 0, +-1) for vx 2 / 4 / 6 / 7
V numbers per command: steady = mean vx of the last 4 s; bias and % of the command; overshoot = how far the 0.2-s
smoothed speed went beyond the command in the command's direction (0 = never beyond); t90 = time to 90 % of the command.
Turn table (every Y__ / Z__ run found under <out>, d1_meas's included), last 6 s: yaw share, forward share, roll max,
front / rear track (mm) and same-side wheel-centre minimum (mm), front wheel fore-aft offset from the thigh joint
(mm, negative = behind), smallest margin to a joint limit per joint type (deg; negative = beyond the range).
Usage (Mars ~/claude_stab): d3_sweep.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402
sys.argv = _argv

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
SWEEP = (-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0)
LAGS = tuple(int(v) for v in os.environ.get("XT_D3_LAGS", "0,20").split(","))      # Codex 145: all four for the gate
ZLAGS = tuple(int(v) for v in os.environ.get("XT_D3_ZLAGS", "0").split(","))
LIM ={"hip": (-0.838, 0.838), "thigh": (-1.717, 2.576), "calf": (-2.800, -0.860)}      # joint ranges (rad)
HB = [int(yg.m.body_parentid[yg.m.body_parentid[b]]) for b in yg.WB]                     # thigh bodies


def g(v):
    return f"{v:g}"


CASES = [(f"V__c{g(c)}_lat{lag}", (c, 0.0, 0.0), lag) for c in SWEEP for lag in LAGS] + \
        [(f"Z__vx{g(vx)}_wz{wz:+g}" + (f"_lat{lag}" if lag else ""), (vx, 0.0, wz), lag)
         for vx in (2.0, 4.0, 6.0, 7.0) for wz in (1.0, -1.0) for lag in ZLAGS]


def run(lab, pol, name, cmd, lag, s):
    out = os.path.join(OUT, lab, f"{name}__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [yg.PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "d3", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--cmd-vel"] + [g(c) for c in cmd]
        if lag:
            a += ["--latency-ms", str(lag)]
        if name[0] == "V":
            a += ["--heading-hold", "line" if cmd[0] > 0 else "off", "--duration", "12"]
        else:
            a += ["--heading-hold", "off", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": yg.RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(a, cwd=yg.RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, cmd, lag, s, out


def verdict(mt):
    return "fell" if mt.get("fell") else "self" if mt.get("self_collision") else "body" if mt.get("body_contact") else "ok"


def sweep(out, c):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, vx = z["t"], z["vx"]
    k0 = int(np.argmax(np.abs(z["cmd_vx"]) > 0.05)) if "cmd_vx" in z.files else int(np.argmax(t >= t[0] + 1.0))
    sg = 1.0 if c > 0 else -1.0
    v = sg * vx[k0:]                                          # speed along the commanded direction
    sm = np.convolve(v, np.ones(10) / 10, mode="valid") if len(v) > 20 else v
    w = t >= t[-1] - 4.0
    hit = np.nonzero(v >= 0.9 * abs(c))[0]
    return dict(v=float(vx[w].mean()), over=float(max(sm.max() - abs(c), 0.0)), sd=float(vx[w].std()),
                t90=float(t[k0 + hit[0]] - t[k0]) if hit.size else float("nan"), verdict=verdict(mt))


def turn(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = np.nonzero(t >= t[-1] - 6.0)[0][::2]
    q = z["jpos"][w]
    W, Hh = [], []
    for row in q:
        yg.d.qpos[:] = yg.m.qpos0
        yg.d.qpos[yg.ADR] = row
        mujoco.mj_kinematics(yg.m, yg.d)
        W.append([yg.d.xpos[b].copy() for b in yg.WB])
        Hh.append([yg.d.xpos[b].copy() for b in HB])
    W, Hh = np.array(W), np.array(Hh)
    gap = np.minimum(np.linalg.norm(W[:, 0] - W[:, 2], axis=1), np.linalg.norm(W[:, 1] - W[:, 3], axis=1))
    mar = {}
    for k, (name, (lo, hi)) in enumerate(LIM.items()):
        a = q[:, [k, 4 + k, 8 + k, 12 + k]]
        mar[name] = float(np.degrees(np.minimum(a - lo, hi - a).min()))
    ww = t >= t[-1] - 6.0
    return dict(wz=float(z["wz"][ww].mean()), vx=float(z["vx"][ww].mean()), roll=float(np.degrees(np.abs(z["roll"][ww])).max()),
                trf=1000 * float(np.median(W[:, 0, 1] - W[:, 1, 1])), trr=1000 * float(np.median(W[:, 2, 1] - W[:, 3, 1])),
                trmin=1000 * float(np.percentile(np.minimum(W[:, 0, 1] - W[:, 1, 1], W[:, 2, 1] - W[:, 3, 1]), 5)),
                gap=1000 * float(gap.min()), fw=1000 * float(np.median((W[:, :2, 0] - Hh[:, :2, 0]).mean(1))),
                mar=mar, verdict=verdict(mt))


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, n, c, lag, s) for n, c, lag in CASES for s in (0, 1, 2) for lab, pol in POL.items()]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "16"))) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
labs = list(POL)
res = {}
for lab, name, cmd, lag, s, out in done:
    if name[0] != "V":
        continue
    try:
        res.setdefault((cmd[0], lag, lab), []).append(sweep(out, cmd[0]))
    except Exception as e:                                           # noqa: BLE001
        print("FAILED", lab, name, s, type(e).__name__, str(e)[:80])
print(f"runs {len(done)}")
for lag in LAGS:
    print(f"\n######## V: speed sweep from standing, action delay {lag} ms (mean of 3 noise seeds; overshoot = worst seed)")
    print("command | " + " | ".join(f"{lab:>9s}: steady   bias   % of cmd  overshoot  t90 s  sd   " for lab in labs))
    for c in SWEEP:
        cells = []
        for lab in labs:
            rs = res.get((c, lag, lab), [])
            if not rs:
                cells.append(" " * 58)
                continue
            v = float(np.mean([x["v"] for x in rs]))
            bad = "" if all(x["verdict"] == "ok" for x in rs) else " !" + ",".join(x["verdict"] for x in rs)
            cells.append(f"{'':9s}  {v:+6.2f} {v - c:+6.2f}   {100 * v / c:5.0f}    {max(x['over'] for x in rs):6.2f}   "
                         f"{np.nanmean([x['t90'] for x in rs]) if any(np.isfinite(x['t90']) for x in rs) else float('nan'):5.2f} "
                         f"{np.mean([x['sd'] for x in rs]):5.2f}{bad}")
        print(f" {c:+5.2f}  | " + " | ".join(cells))

print("\n######## turns: stability and posture, last 6 s (mean of the seeds; gap / margins = worst seed)")
print("case                    label      | n | yaw %  fwd % | roll max | track F / R med  narrowest p5 | same-side gap min | "
      "front wheel vs hip mm | joint margin deg hip thigh calf | verdicts")
rows = {}
for p in sorted(glob.glob(os.path.join(OUT, "*", "[YZ]__*__s*"))):
    if not os.path.exists(os.path.join(p, "timeseries.npz")):
        continue
    lab, name = os.path.basename(os.path.dirname(p)), os.path.basename(p).rsplit("__s", 1)[0]
    m = re.match(r"[YZ]__vx([0-9.]+)_wz([+-][0-9.]+)", name)
    if not m or lab not in POL:
        continue
    try:
        r = turn(p)
    except Exception as e:                                           # noqa: BLE001
        print("FAILED", lab, name, type(e).__name__, str(e)[:80])
        continue
    r["cmd"] = (float(m.group(1)), float(m.group(2)))
    rows.setdefault((float(m.group(1)), "_mu" in name, abs(float(m.group(2))), name, lab), []).append(r)
last = None
for key in sorted(rows):
    vx, mu, wzabs, name, lab = key
    rs = rows[key]
    if name != last and last is not None and lab == labs[0]:
        print()
    last = name
    cv, cw = rs[0]["cmd"]
    f = lambda k: float(np.mean([x[k] for x in rs]))  # noqa: E731
    fwd = f"{100 * f('vx') / cv:5.0f}" if cv else "    -"
    print(f"{name:23s} {lab:10s} | {len(rs)} | {100 * f('wz') / cw:5.0f}  {fwd} | {max(x['roll'] for x in rs):6.1f}   | "
          f"{f('trf'):5.0f} / {f('trr'):5.0f}      {min(x['trmin'] for x in rs):5.0f}       | {min(x['gap'] for x in rs):8.1f}          | "
          f"{f('fw'):+8.0f}              | {min(x['mar']['hip'] for x in rs):+6.1f} {min(x['mar']['thigh'] for x in rs):+6.1f} "
          f"{min(x['mar']['calf'] for x in rs):+6.1f}        | {' '.join(x['verdict'] for x in rs)}")
print("D3_DONE")
