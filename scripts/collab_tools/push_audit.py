"""Push-recovery scoring audit (25 Nov, ChatGPT Round 86). The evaluator's rule: recovered = planar velocity error to
the COMMAND stays below tol = max(0.2, 1.5 x mean error over the 1 s before the push) for 0.5 s, within 4 s after the
push ends. A policy that overshoots its command before the push gets a looser tolerance.
For every push in every case, re-score with the official tolerance and with two common absolute criteria:
  abs_cmd  : error to the command <= 0.2 m/s for 0.5 s
  abs_pre  : error to the PRE-PUSH mean velocity <= 0.2 m/s for 0.5 s (disturbance rejection independent of bias)
plus pre-push error, peak error and post-push integrated |error| (4 s). Read-only on saved runs.
Usage: push_audit.py <deva_sweep dir> <label> [<label> ...]   (labels = battery folder names)"""
import glob
import json
import os
import sys

import numpy as np

WIN, SET, TOL = 4.0, 0.5, 0.2


def rec_time(err, t, after, n, tol):
    if after.size < n:
        return np.nan
    worst = np.lib.stride_tricks.sliding_window_view(err[after], n).max(axis=1)
    ok = np.nonzero(worst <= tol)[0]
    return float(t[after[ok[0]]] - t[after[0]]) if ok.size else np.nan


def audit(case_dir):
    z = np.load(os.path.join(case_dir, "timeseries.npz"))
    t, vx, vy, cx, cy, p = z["t"], z["vx"], z["vy"], z["cmd_vx"], z["cmd_vy"], z["pushing"].astype(bool)
    dt = float(np.median(np.diff(t)))
    n = max(1, int(round(SET / dt)))
    e_cmd = np.hypot(vx - cx, vy - cy)
    edges = np.flatnonzero(np.diff(p.astype(int)) != 0) + 1
    starts = [i for i in edges if p[i]] + ([0] if p[0] else [])
    out = []
    for s in sorted(starts):
        e_idx = s + int(np.argmin(p[s:])) if not p[s:].all() else len(t) - 1
        t0, t1 = t[s], t[e_idx]
        pre = (t >= t0 - 1.0) & (t < t0)
        after = np.flatnonzero((t >= t1) & (t <= t0 + WIN))
        pre_err = float(e_cmd[pre].mean())
        tol = max(TOL, 1.5 * pre_err)
        vpre = np.array([vx[pre].mean(), vy[pre].mean()])
        e_pre = np.hypot(vx - vpre[0], vy - vpre[1])
        out.append(dict(pre_v=float(vpre[0]), cmd=float(cx[s]), pre_err=pre_err, tol=tol,
                        peak=float(e_cmd[(t >= t0) & (t <= t0 + WIN)].max()),
                        off=rec_time(e_cmd, t, after, n, tol), abs_cmd=rec_time(e_cmd, t, after, n, TOL),
                        abs_pre=rec_time(e_pre, t, after, n, TOL), iae=float(e_cmd[after].sum() * dt)))
    return out


root = sys.argv[1]
summary = {}
for lab in sys.argv[2:]:
    rows = []
    for mf in sorted(glob.glob(os.path.join(root, lab, "*", "*", "metrics.json"))):
        if not json.load(open(mf)).get("pushes"):
            continue
        d = os.path.dirname(mf)
        for r in audit(d):
            r["case"] = os.path.relpath(d, os.path.join(root, lab))
            rows.append(r)
    summary[lab] = rows
fmt = lambda x: "  -  " if not np.isfinite(x) else f"{x:5.2f}"  # noqa: E731
labs = sys.argv[2:]
cases = sorted({r["case"] for rs in summary.values() for r in rs})
print("per push: pre_v | pre_err tol | recover s: official / abs-to-cmd / abs-to-pre-push | IAE 4 s   ('-' = never in 4 s)")
for c in cases:
    line = f"{c:24s}"
    for lab in labs:
        for r in [r for r in summary[lab] if r["case"] == c][:1]:
            line += (f" || {r['pre_v']:4.2f} | {r['pre_err']:4.2f} {r['tol']:4.2f} | {fmt(r['off'])} {fmt(r['abs_cmd'])} "
                     f"{fmt(r['abs_pre'])} | {r['iae']:4.2f}")
    print(line)
print()
for lab in labs:
    rs = summary[lab]
    k = len(rs)
    f = lambda key: sum(np.isfinite(r[key]) for r in rs)  # noqa: E731
    med = lambda key: np.nanmedian([r[key] for r in rs]) if rs else np.nan  # noqa: E731
    print(f"{lab:28s} pushes {k:3d}  recovered official {f('off'):3d}  abs-to-cmd {f('abs_cmd'):3d}  "
          f"abs-to-pre {f('abs_pre'):3d}  | median tol {med('tol'):.2f}  median IAE {med('iae'):.2f}  "
          f"median abs-to-pre time {med('abs_pre'):.2f} s")
