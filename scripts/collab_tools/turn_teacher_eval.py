"""How do our trained policies turn and move sideways? (ChatGPT Round 60, phase 1.) Runs the judge-style MuJoCo
evaluator (rith/scripts/eval_scenario_dhav1w.py, heading hold OFF) for each policy x command, 8 s, then analyses the
time series: achieved wz / vy (steady part, after 2 s), translation drift, hip abduction (mean offset, oscillation
amplitude, velocity rms), thigh / calf excursion, wheel speeds left vs right, roll / pitch / height, self-contacts.
Usage (Mars, from ~/claude_stab): turn_teacher_eval.py <out_dir> <label>=<policy_jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = sys.argv[1]
POLICIES = dict(a.split("=", 1) for a in sys.argv[2:])
CMDS = [(0, 0, 0.4), (0, 0, -0.4), (0, 0, 0.8), (0, 0, -0.8), (0, 0, 1.0), (0, 0, -1.0), (0.5, 0, 0.5), (0.5, 0, -0.5),
        (1.0, 0, 0.5), (1.0, 0, -0.5), (2.0, 0, 0.5), (2.0, 0, -0.5), (0, 0.2, 0), (0, -0.2, 0), (0, 0.5, 0), (0, -0.5, 0)]
RITH = os.path.expanduser("~/claude_stab/rith")
PY = os.path.expanduser("~/venvs/dhav/bin/python")
LEGS = ("FL", "FR", "RL", "RR")


def run(label, pol, cmd):
    name = f"{label}_{cmd[0]:+.1f}_{cmd[1]:+.1f}_{cmd[2]:+.1f}".replace(".", "p")
    out = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(out, "metrics.json")):
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl"}
        subprocess.run([PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--cmd-vel",
                        *[str(c) for c in cmd], "--heading-hold", "off", "--duration", "8", "--no-plot", "--out", out],
                       cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=open(out + ".err", "w") if os.path.isdir(OUT) else None)
    return label, cmd, out


def analyse(out, cmd):
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                  # noqa: BLE001
        return {"error": str(e)[:80]}
    t = z["t"]
    s = t >= 2.0
    j, jv = z["jpos"][s], z["jvel"][s]
    hip = j[:, [0, 4, 8, 12]]
    thigh, calf = j[:, [1, 5, 9, 13]], j[:, [2, 6, 10, 14]]
    wheel = jv[:, [3, 7, 11, 15]]
    cx, cy, cw = cmd
    r = {"fell": m["metrics"]["fell"], "self": m["metrics"]["self_collision"],
         "vx": float(z["vx"][s].mean()), "vy": float(z["vy"][s].mean()), "wz": float(z["wz"][s].mean()),
         "drift": float(np.hypot(z["px"][-1] - z["px"][0], z["py"][-1] - z["py"][0])) if cx == 0 and cy == 0 else None,
         "hip_mean": hip.mean(0).round(3).tolist(), "hip_amp": (hip.max(0) - hip.min(0)).round(3).tolist(),
         "hip_vel_rms": float(np.sqrt((jv[:, [0, 4, 8, 12]] ** 2).mean())),
         "thigh_amp": float((thigh.max(0) - thigh.min(0)).mean()), "calf_amp": float((calf.max(0) - calf.min(0)).mean()),
         "wheel_mean": wheel.mean(0).round(2).tolist(), "roll": float(np.abs(z["roll"][s]).mean()),
         "pitch": float(z["pitch"][s].mean()), "height": float(z["height"][s].mean()),
         "self_contacts": int(np.sum(z["self_contacts"] > 0))}
    r["att"] = (r["wz"] / cw) if cw else (r["vy"] / cy if cy else None)
    if cx:
        r["att_vx"] = r["vx"] / cx
    return r


os.makedirs(OUT, exist_ok=True)
jobs = [(lb, p, c) for lb, p in POLICIES.items() for c in CMDS]
with cf.ThreadPoolExecutor(max_workers=6) as ex:
    done = list(ex.map(lambda a: run(*a), jobs))
rows = []
for label, cmd, out in done:
    r = analyse(out, cmd)
    r.update(label=label, cmd=cmd)
    rows.append(r)
    if "error" in r:
        print(f"{label:10s} {cmd}: ERROR {r['error']}")
        continue
    att = "" if r["att"] is None else f"{100 * r['att']:6.1f} %"
    print(f"{label:10s} cmd {str(cmd):18s} att {att:>8s}  vx {r['vx']:+.2f} vy {r['vy']:+.2f} wz {r['wz']:+.2f}"
          f"  fell {int(r['fell'])} self {r['self_contacts']:3d}  hip mean {r['hip_mean']} amp {r['hip_amp']} vrms {r['hip_vel_rms']:.2f}"
          f"  thigh/calf amp {r['thigh_amp']:.2f}/{r['calf_amp']:.2f}  wheels {r['wheel_mean']}  roll {r['roll']:.1f}"
          f"  h {r['height']:.3f}" + (f"  drift {r['drift']:.2f}" if r["drift"] is not None else ""), flush=True)
json.dump(rows, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
