"""Joint-stop margin check (26 Nov, the team lead "Yes, check stops"). The only derating xTerra described: a joint at its
LIMIT has its kp reduced until it is back in the normal zone (judge, 10 / 17-18 Nov). This measures how close each
candidate rides its joint stops, and what happens when the evaluator applies that derating (--derate-margin 0.05,
kp x 0.3 inside 0.05 rad of a stop).
Cases (measured leg law, obs-noise 1, heading hold line, 6 noise seeds):
  dash0   100 m from standing at the package max command, empty
  dash10  same with 10 kg on the base
  turn    turn in place at the max yaw command for 8 s
each with derating off and on. Stops from the MJCF: hip +-0.8378, thigh -1.7169 / 2.5758, calf -2.80 / -0.86.
Per policy and case (mean of seeds; min over seeds for margins): held vx, 100 m time, falls, self-contacts, share of
ticks with any joint derated, and per joint type the minimum stop margin [rad], which stop, and the share of ticks
within 0.05 rad (= would derate) and 0.10 rad of a stop.  Usage (Mars): stop_eval.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
SEEDS = range(6)
LO = np.array([-0.8378, -1.7169, -2.80])
HI = np.array([0.8378, 2.5758, -0.86])
SIDE = {(0, 0): "out-", (0, 1): "out+", (1, 0): "back", (1, 1): "fwd", (2, 0): "folded", (2, 1): "straight"}
TYPES = ("hip", "thigh", "calf")
CASES = {
    "dash0": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line"],
    "dash10": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--payload-kg", "10", "--heading-hold", "line"],
    "turn": ["--cmd-vel", "0", "0", "max", "--duration", "8"],
    # extra cases (27 Nov, derating sensitivity): battery E / D style, selected with XT_CASES
    "uneven8": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--terrain", "uneven",
                "--terrain-height", "0.08"],
    "bars10": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--terrain", "bars",
               "--terrain-height", "0.10"],
    "mixed": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--terrain", "uneven", "bars",
              "blocks", "step"],
    "push3": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--push-force", "250",
              "--push-dur", "0.1", "--push-count", "3", "--push-side", "alternate"],
}
_ALL = CASES
CASES = {k: _ALL[k] for k in os.environ.get("XT_CASES", "dash0,dash10,turn").split(",")}
DER_M = os.environ.get("XT_DER_M", "0.05")          # derating band [rad] and kp multiplier inside it
DER_KP = os.environ.get("XT_DER_KP", "0.3")
DERS = tuple(int(x) for x in os.environ.get("XT_DERS", "0,1").split(","))


def run(lab, pol, case, der, s):
    out = os.path.join(OUT, f"{lab}_{case}_d{der}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "st", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--out", out] + CASES[case]
        if der:
            cmd += ["--derate-margin", DER_M, "--derate-kp-scale", DER_KP]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, case, der, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    cv = np.abs(z["cmd_vx"]) + np.abs(z["cmd_wz"])
    on = np.nonzero(cv > 0.05)[0]
    i0 = on[0] if on.size else 0
    q = z["jpos"][i0:, :16].reshape(-1, 4, 4)[:, :, :3]          # ticks x leg x (hip, thigh, calf)
    dlo, dhi = q - LO, HI - q
    r = dict(held=float(mt.get("vx_held") or np.nan), dash=float(mt.get("dash_time_s") or np.nan),
             fell=float(bool(mt.get("fell"))), sc=float(bool(mt.get("self_collision"))),
             body=float(bool(mt.get("body_contact"))), done=float(bool(mt.get("completed"))),
             der=float(mt.get("derate_frac") if mt.get("derate_frac") is not None else np.nan))
    for k, nm in enumerate(TYPES):
        m = np.minimum(dlo[:, :, k], dhi[:, :, k])                  # ticks x legs
        lo_min, hi_min = float(dlo[:, :, k].min()), float(dhi[:, :, k].min())
        r[nm + "_min"] = min(lo_min, hi_min)
        r[nm + "_side"] = SIDE[(k, int(hi_min < lo_min))]
        r[nm + "_in05"] = float((m.min(1) < 0.05).mean())
        r[nm + "_in10"] = float((m.min(1) < 0.10).mean())
    return r


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, p, c, d, s) for lab, p in POL.items() for c in CASES for d in DERS for s in SEEDS]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "20"))) as ex:
    res = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
rows = {}
for lab, case, der, out in res:
    try:
        rows.setdefault((lab, case, der), []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print(f"derating band {DER_M} rad, kp x {DER_KP}; 'body' = runs with a body (non-wheel) ground contact; 'done' = completed")
print("label       case   der | held  100m   | fall sc body done | derated | " +
      " | ".join(f"{n:5s} min  side      <.05   <.10" for n in TYPES))
for lab in POL:
    for case in CASES:
        for der in DERS:
            r = rows.get((lab, case, der), [])
            if not r:
                continue
            g = lambda k: float(np.nanmean([x[k] for x in r]))  # noqa: E731
            parts = []
            for n in TYPES:
                j = int(np.argmin([x[n + "_min"] for x in r]))
                parts.append(f"{r[j][n + '_min']:+.3f} {r[j][n + '_side']:8s} {100 * g(n + '_in05'):5.1f}% "
                             f"{100 * g(n + '_in10'):5.1f}%")
            print(f"{lab:11s} {case:6s} {'on ' if der else 'off'} | {g('held'):5.2f} {g('dash'):6.2f} | "
                  f"{sum(x['fell'] for x in r):3.0f} {sum(x['sc'] for x in r):2.0f} {sum(x['body'] for x in r):4.0f} "
                  f"{sum(x['done'] for x in r):2.0f}/{len(r)} | {100 * g('der'):6.1f}% | "
                  + " | ".join(parts))
print("STOPS_DONE")
