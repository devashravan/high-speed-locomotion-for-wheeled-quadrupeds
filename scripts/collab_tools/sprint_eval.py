"""Phase 3 sprint / gait measurements (ChatGPT Round 67) with the judge-style evaluator (measured leg law, line hold).
For each package: 100 m from standing (settle 1 s and 3 s, seeds 0-2) at the package's declared max, and fixed commands
of 3 / 4 / 5 / 6 m/s for 10 s (equal-speed comparison). From metrics.json and timeseries.npz: 100 m time, cruise
(held) and peak speed, time to 2 / 4 m/s and to 90 % of the command, overshoot, cross-track peak, launch dip (max
nose-down pitch in the first 3 s), launch minimum height, flight fraction (no ground force), landing force p95,
mechanical COT (whole run and steady), leg / wheel saturation, wheel slip, pitch / roll RMS, falls and self-contact.
Usage (Mars, ~/claude_stab): sprint_eval.py <out_dir> <label>=<policy_jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = sys.argv[1]
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")


def run(label, pol, kind, arg, seed):
    name = f"{label}_{kind}{arg}_s{seed}".replace(".", "p")
    out = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--leg-curve", "measured",
               "--no-plot", "--seed", str(seed), "--heading-hold", "line", "--out", out]
        if kind == "dash":
            cmd += ["--cmd-vel", "max", "0", "0", "--distance", "100", "--settle-s", str(arg), "--duration", "40"]
        else:
            cmd += ["--cmd-vel", str(arg), "0", "0", "--settle-s", "1", "--duration", "10"]
        subprocess.run(cmd, cwd=RITH, env={**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1"},
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return label, kind, arg, seed, out


def analyse(out):
    try:
        r = json.load(open(os.path.join(out, "metrics.json")))
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return None
    m, t = r["metrics"], z["t"]
    cmd = float(np.max(z["cmd_vx"]))
    go = t >= t[np.argmax(z["cmd_vx"] > 0.1)] if np.any(z["cmd_vx"] > 0.1) else t >= 0
    t0 = t[go][0]
    vx = z["vx"]

    def t_to(v):
        k = np.nonzero(go & (vx >= v))[0]
        return float(t[k[0]] - t0) if len(k) else float("nan")

    first3 = go & (t <= t0 + 3.0)
    dip = float(np.max(z["pitch"][first3])) if first3.any() else float("nan")        # + = nose down (evaluator)
    grf = z["grf_total"]
    moving = go & (t >= t0 + 1.0)
    return {"fell": bool(m["fell"]), "self": bool(m["self_collision"]), "time100": m.get("dash_time_s"),
            "held": m["vx_held"], "peak": m["vx_peak"], "cmd": cmd, "t2": t_to(2.0), "t4": t_to(4.0),
            "t90": t_to(0.9 * cmd), "over": float(max(0.0, np.max(vx[go]) - cmd)), "cross": m["lateral_peak_m"],
            "dip": dip, "hmin": float(np.min(z["height"][first3])) if first3.any() else float("nan"),
            "flight": float(np.mean(grf[moving] < 5.0)) if moving.any() else float("nan"),
            "land95": float(np.percentile(grf[moving], 95)) if moving.any() else float("nan"),
            "cot": m["cot"], "cot_steady": m["cot_steady"], "leg_sat": m["leg_sat_frac"], "wheel_sat": m["wheel_sat_frac"],
            "slip": m["wheel_slip_mean"], "pitch_rms": m["pitch_err_rms_deg"], "roll_rms": m["roll_err_rms_deg"]}


os.makedirs(OUT, exist_ok=True)
jobs = [(lb, p, "dash", s, sd) for lb, p in POL.items() for s in (1, 3) for sd in (0, 1, 2)]
jobs += [(lb, p, "v", v, 0) for lb, p in POL.items() for v in (3.0, 4.0, 5.0, 6.0)]
with cf.ThreadPoolExecutor(max_workers=6) as ex:
    done = list(ex.map(lambda a: run(*a), jobs))
rows = []
for label, kind, arg, seed, out in done:
    a = analyse(out)
    if a:
        a.update(label=label, kind=kind, arg=arg, seed=seed)
        rows.append(a)
json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


def fmt(x, f="{:.2f}"):
    return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


print("label            run       100m s  held  peak   t2   t4  t90  over cross  dip  hmin flight land95  cot  cotSt legSat fell self")
for lb in POL:
    for kind, arg in [("dash", 1), ("dash", 3)] + [("v", v) for v in (3.0, 4.0, 5.0, 6.0)]:
        rs = [r for r in rows if r["label"] == lb and r["kind"] == kind and r["arg"] == arg]
        if not rs:
            continue
        avg = lambda k: float(np.nanmean([r[k] if r[k] is not None else np.nan for r in rs]))   # noqa: E731
        print(f"{lb:16s} {kind}{arg:<6}  {fmt(avg('time100'))} {fmt(avg('held'))} {fmt(avg('peak'))} {fmt(avg('t2'))} "
              f"{fmt(avg('t4'))} {fmt(avg('t90'))} {fmt(avg('over'))} {fmt(avg('cross'))} {fmt(avg('dip'), '{:4.1f}')} "
              f"{fmt(avg('hmin'), '{:.3f}')} {fmt(avg('flight'))} {fmt(avg('land95'), '{:5.0f}')} {fmt(avg('cot'))} "
              f"{fmt(avg('cot_steady'))} {fmt(avg('leg_sat'))}  {sum(r['fell'] for r in rs)}/{len(rs)}  {sum(r['self'] for r in rs)}")
