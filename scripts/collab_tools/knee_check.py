"""Knee-stop check for any DHAV-1W policy (27 Nov). Copy this file into the repo's scripts/ folder (the repo must have
scripts/eval_scenario_dhav1w.py with the --derate-margin option, i.e. branch rith-run or a copy of it) and run from the
repo root:

    python scripts/knee_check.py <policy_jit.pt> [--seeds 3] [--cmd max] [--out out/knee_check]

What it does: runs the 100 m dash from standing on the judge's measured leg curve with sensor noise, three ways:
  1. normal                      (what the judge's sim does today: no derating)
  2. mild derating               (within 0.05 rad of a joint limit the joint's kp is multiplied by 0.3)
  3. strong derating             (kp multiplied by 0.1)
and prints, per condition (mean of the seeds): peak and held forward speed, 100 m time, falls, self-contacts, the share
of the run with any joint derated, and for the knee (calf joint, limits -2.80 .. -0.86 rad):
  min margin   smallest distance to the STRAIGHT stop (-0.86 rad) seen in the run; negative = went past the stop
  near stop    share of the run with a knee within 0.05 rad of the straight stop (or past it), front legs / rear legs
How to read it: a policy is "riding the knee stop" if near-stop is more than a few percent in the normal run. It is
exposed if the held speed drops a lot, or it falls, in the derating runs (xTerra: a joint at its limit is derated on
hardware, and their sim does not model that yet)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--cmd", default="max", help="forward command in m/s, or 'max' = the deploy.yaml limit")
ap.add_argument("--out", default="out/knee_check")
ap.add_argument("--payload-kg", type=float, default=0.0)
a = ap.parse_args()

ev = Path("scripts/eval_scenario_dhav1w.py")
if not ev.exists() or "--derate-margin" not in ev.read_text(encoding="utf-8", errors="ignore"):
    sys.exit("Run from the repo root; scripts/eval_scenario_dhav1w.py with --derate-margin is required (branch rith-run).")
CONDS = [("normal", []), ("mild x0.3", ["--derate-margin", "0.05", "--derate-kp-scale", "0.3"]),
         ("strong x0.1", ["--derate-margin", "0.05", "--derate-kp-scale", "0.1"])]
STOP, CALF = -0.86, [2, 6, 10, 14]                      # FL FR RL RR calf columns in the 16-joint vector
rows = []
for ci, (name, extra) in enumerate(CONDS):
    rs = []
    for s in range(a.seeds):
        out = Path(a.out) / f"c{ci}_s{s}"
        if not (out / "metrics.json").exists():
            cmd = [sys.executable, str(ev), "--policy", a.policy, "--name", "knee", "--leg-curve", "measured", "--no-plot",
                   "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
                   "--cmd-vel", a.cmd, "0", "0", "--distance", "100", "--out", str(out)] + extra
            if a.payload_kg > 0:
                cmd += ["--payload-kg", str(a.payload_kg)]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not (out / "metrics.json").exists():
            print(f"run failed: {out} (try the command by hand)"); continue
        m = json.load(open(out / "metrics.json"))["metrics"]
        z = np.load(out / "timeseries.npz")
        on = np.abs(z["cmd_vx"]) > 0.05
        marg = STOP - z["jpos"][on][:, CALF]                          # > 0 inside the range, < 0 past the stop
        rs.append(dict(peak=float(m.get("vx_peak") or np.nan), held=float(m.get("vx_held") or np.nan),
                       t=float(m.get("dash_time_s") or np.nan), fell=bool(m.get("fell")),
                       sc=bool(m.get("self_collision")), der=float(m.get("derate_frac") or 0.0),
                       mn=float(marg.min()), front=float((marg[:, :2].min(1) < 0.05).mean()),
                       rear=float((marg[:, 2:].min(1) < 0.05).mean())))
    rows.append((name, rs))
print(f"policy: {a.policy}   command: {a.cmd}   payload: {a.payload_kg} kg   seeds: {a.seeds}")
print("condition    | peak   held  | 100 m   | falls self | derated | knee min margin | near stop front / rear")
for name, rs in rows:
    if not rs:
        continue
    g = lambda k: float(np.nanmean([r[k] for r in rs]))               # noqa: E731
    print(f"{name:12s} | {g('peak'):5.2f}  {g('held'):5.2f} | {g('t'):6.2f}  | {sum(r['fell'] for r in rs):3d}  "
          f"{sum(r['sc'] for r in rs):3d}  | {100 * g('der'):5.1f} % | {min(r['mn'] for r in rs):+.3f} rad      | "
          f"{100 * g('front'):5.1f} % / {100 * g('rear'):5.1f} %")
