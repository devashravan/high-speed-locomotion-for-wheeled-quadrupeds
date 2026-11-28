"""Objective C corner analysis: leg torque against the evaluator's own torque-speed limit (measured leg curve).
Usage (from ~/claude_stab/rith): corner_tq.py <policy_jit for the actuator model> <run dir> [<run dir> ...]
For every run (timeseries.npz from eval_scenario_dhav1w.py): the event tick (fall = last tick, else first self /
body contact, else the end), and for FL / FR / RL / RR thigh and calf:
  sat  = share of policy ticks with |tau| >= 98 % of the limit at that tick's joint speed (same side as tau),
  use  = mean |tau| / limit,
over two windows: STEADY (progress 10-20 m, or the whole run after settle if shorter) and LAST (1 s before the event).
Also the mean wheel Fz per wheel in LAST (XT_EVAL_WHEEL_LOG runs) and the static zero-speed limit (effort)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import eval_scenario_dhav1w as es  # noqa: E402

pol, runs = sys.argv[1], sys.argv[2:]
args = es.build_parser().parse_args(["--policy", pol, "--leg-curve", "measured", "--no-plot"])
rt = es.build_runtime("tq", args.policy, args.deploy_cfg, args.legacy, args.cmd_pose, height_min=None, actuator_args=args)
names = list(es.drv.POLICY_JOINT_NAMES)
cols = {f"{l}_{p}": names.index(f"{l}_{p}_joint") for l in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf")}
eff = np.abs(np.asarray(rt.actuator.effort, dtype=float))
print("joint order:", names)
print("static limit (effort) N m:", {k: round(float(eff[c]), 1) for k, c in cols.items()})


def limits(dq):
    lo, hi = np.empty_like(dq), np.empty_like(dq)
    for i, row in enumerate(dq):
        _, a, b = rt.actuator.clip(np.zeros(len(row)), row)
        lo[i], hi[i] = a, b
    return lo, hi


def stats(tau, lo, hi, sel):
    out = {}
    lim = np.where(tau >= 0, hi, -lo)
    lim = np.where(lim > 1e-6, lim, np.nan)
    r = np.abs(tau) / lim
    for k, c in cols.items():
        x = r[sel, c]
        out[k] = (float(np.nanmean(x >= 0.98)) if x.size else np.nan, float(np.nanmean(x)) if x.size else np.nan)
    return out


hdr = "  ".join(f"{k:>9s}" for k in cols)


def support(z, sel, n):
    """Over the selected ticks: share with >= 3 wheels loaded (Fz > 15 N), share with the whole-robot COM ground
    projection inside the loaded wheels' polygon, mean signed margin (mm, + inside) on the >= 3-wheel ticks, and
    the share of ticks each wheel is loaded (FL FR RL RR, wheel order of the wheel log)."""
    if not all(k in z.files for k in ("wheel_force_w", "wheel_pos_w", "com_w")):
        return ""
    m = min(n, len(z["wheel_force_w"]), len(z["wheel_pos_w"]), len(z["com_w"]))
    s = np.flatnonzero(sel[:m])
    if not s.size:
        return ""
    fz = z["wheel_force_w"][s][..., 2] if z["wheel_force_w"].ndim == 3 else z["wheel_force_w"][s]
    fz = np.abs(fz)
    pw, cw = z["wheel_pos_w"][s][..., :2], z["com_w"][s][:, :2]
    on = fz > 15.0
    three, inside, marg = 0, 0, []
    for k in range(len(s)):
        pts = pw[k][on[k]]
        if len(pts) < 3:
            continue
        three += 1
        c = pts.mean(0)
        pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
        d = []
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            e = b - a
            d.append((e[0] * (cw[k][1] - a[1]) - e[1] * (cw[k][0] - a[0])) / (np.linalg.norm(e) + 1e-9))
        mm = 1000 * min(d)
        marg.append(mm)
        inside += mm > 0
    nn = len(s)
    # whole-robot COM minus the centroid of the four wheel centres, in the robot's heading frame (mm; +x fwd, +y left)
    off = cw - pw.mean(1)
    yaw = z["yaw"][s]
    ox = off[:, 0] * np.cos(yaw) + off[:, 1] * np.sin(yaw)
    oy = -off[:, 0] * np.sin(yaw) + off[:, 1] * np.cos(yaw)
    return (f" | >=3 wheels {three / nn:4.2f}  COM inside {inside / nn:4.2f}  margin {np.mean(marg) if marg else np.nan:6.1f} mm"
            f"  loaded share " + " ".join(f"{v:4.2f}" for v in on.mean(0))
            + f"  COM-footprint offset x {1000 * ox.mean():+5.0f} y {1000 * oy.mean():+5.0f} mm")
for pattern in runs:
    for p in sorted(glob.glob(pattern)):
        if not os.path.exists(f"{p}/timeseries.npz"):
            continue
        z = np.load(f"{p}/timeseries.npz")
        me = json.load(open(f"{p}/metrics.json"))["metrics"]
        t, prog = z["t"], z["progress"]
        n = min(len(t), len(z["tau"]), len(z["jvel"]))
        tau, dq = z["tau"][:n], z["jvel"][:n]
        lo, hi = limits(dq)
        fell, sc, bc = bool(me.get("fell")), bool(me.get("self_collision")), bool(me.get("body_contact"))
        if fell:
            i = n - 2
        elif sc and z["self_contacts"].any():
            i = int(np.argmax(z["self_contacts"][:n] > 0))
        elif bc and z["body_contacts"].any():
            i = int(np.argmax(z["body_contacts"][:n] > 0))
        else:
            i = n - 2
        ver = "fell" if fell else "self" if sc else "body" if bc else "ok"
        idx = np.arange(n)
        last = (t[:n] >= t[i] - 1.0) & (idx <= i)
        steady = (prog[:n] >= 10) & (prog[:n] <= 20) & (idx < i - 50)
        if steady.sum() < 25:
            steady = (t[:n] >= t[0] + 1.5) & (idx < i - 50)
        S, L = stats(tau, lo, hi, steady), stats(tau, lo, hi, last)
        fz = ""
        if "wheel_force_w" in z.files and len(z["wheel_force_w"]):
            f = z["wheel_force_w"]
            m = min(len(f), n)
            w = last[:m]
            fz = " Fz " + " ".join(f"{v:5.0f}" for v in (f[:m][w][..., 2].mean(0) if f.ndim == 3 else f[:m][w].mean(0)))
        print(f"{os.path.basename(os.path.dirname(p))[:22]:22s} {os.path.basename(p):24s} {ver:4s} "
              f"at {prog[min(i, n - 1)]:5.1f} m  vx(-1s) {z['vx'][max(i - 50, 0)]:4.2f}{fz}")
        print(f"{'':48s}{hdr}")
        print(f"{'':30s}STEADY sat/use  " + "  ".join(f"{S[k][0]:4.2f}/{S[k][1]:4.2f}" for k in cols)
              + support(z, steady, n))
        print(f"{'':30s}LAST   sat/use  " + "  ".join(f"{L[k][0]:4.2f}/{L[k][1]:4.2f}" for k in cols)
              + support(z, last, n))
print("CORNER_TQ_DONE")
