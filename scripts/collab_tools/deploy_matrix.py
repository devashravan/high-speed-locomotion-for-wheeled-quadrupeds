"""Deployment sensitivity matrix (ChatGPT Round 82, P1): judge-style evaluator, obs-noise 1, noise seeds 0-1.
LAW: measured vs linear leg law on: stand 10 s; 100 m dash from a 1 s stand; fixed 4 m/s 10 s; max-speed turn (cmd max,
wz 0.5, 10 s); 10 kg centred payload dash; 10 cm blocks at 3 m/s. LATENCY (measured law): 0 / 10 / 20 / 30 ms on a dash,
a max-speed turn, braking (max 6 s then 0 for 4 s) and 6 cm bars at 3 m/s. Per case: falls, self-contact, 100 m time or
held speed, |wz| / |vx| tracking error over the last 4 s, pitch / roll peak, min clearance, leg saturation, and for braking
the distance travelled after the stop command. Usage (Mars): deploy_matrix.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
LAW_CASES = {
    "stand": ["--cmd-vel", "0", "0", "0", "--duration", "10"],
    "dash": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--duration", "40", "--heading-hold", "line"],
    "fix4": ["--cmd-vel", "4", "0", "0", "--duration", "10", "--heading-hold", "line"],
    "turn": ["--cmd-vel", "max", "0", "0.5", "--duration", "10"],
    "pay10": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--duration", "40", "--payload-kg", "10", "--heading-hold", "line"],
    "blocks10": ["--cmd-vel", "3", "0", "0", "--duration", "12", "--terrain", "blocks", "--terrain-height", "0.10", "--heading-hold", "line"],
}
LAT_CASES = {
    "dash": LAW_CASES["dash"], "turn": LAW_CASES["turn"],
    "brake": ["--cmd-schedule", "0:6,0,0", "6:0,0,0", "--duration", "10", "--heading-hold", "line"],
    "bars6": ["--cmd-vel", "3", "0", "0", "--duration", "12", "--terrain", "bars", "--terrain-height", "0.06", "--heading-hold", "line"],
}
JOBS = [(f"law_{law}_{c}", law, None, args) for law in ("measured", "linear") for c, args in LAW_CASES.items()] + \
       [(f"lat{ms}_{c}", "measured", ms, args) for ms in (0, 10, 20, 30) for c, args in LAT_CASES.items()]


def run(lab, pol, name, law, ms, args, ns):
    out = os.path.join(OUT, f"{lab}_{name}_n{ns}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--leg-curve", law, "--no-plot",
               "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--settle-s", "1", "--out", out] + args
        if ms is not None:
            cmd += ["--latency-ms", str(ms)]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, name, out


def score(name, out):
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return None
    t = z["t"]
    s = t >= t[-1] - 4.0
    r = dict(fell=bool(m["fell"]), self=bool(m["self_collision"]), t100=m.get("dash_time_s") or np.nan,
             held=m["vx_held"], wz_err=float(np.mean(np.abs(z["wz"][s] - z["cmd_wz"][s]))),
             vx_err=float(np.mean(np.abs(z["vx"][s] - z["cmd_vx"][s]))), pitch=m["pitch_peak_deg"], roll=m["roll_peak_deg"],
             clear=1000 * (m["min_clearance_m"] if m["min_clearance_m"] is not None else np.nan), legsat=m["leg_sat_frac"])
    if name.endswith("brake"):
        k = np.nonzero(z["cmd_vx"] < 0.1)[0]
        k = k[k > 10]
        if len(k):
            r["brake_m"] = float(np.hypot(z["px"][-1] - z["px"][k[0]], z["py"][-1] - z["py"][k[0]]))
    return r


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, n, law, ms, a, ns) for lab, pol in POL.items() for n, law, ms, a in JOBS for ns in (0, 1)]
with cf.ThreadPoolExecutor(6) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res = {}
for lab, name, out in done:
    r = score(name, out)
    if r:
        res.setdefault(lab, {}).setdefault(name, []).append(r)
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
keys = ("t100", "held", "vx_err", "wz_err", "pitch", "roll", "clear", "legsat", "brake_m")
for lab, g in res.items():
    print(f"== {lab}")
    for name, rows in g.items():
        f = lambda k: np.nanmean([r.get(k, np.nan) for r in rows])     # noqa: E731
        print(f"  {name:18s} n={len(rows)} fell={sum(r['fell'] for r in rows)} self={sum(r['self'] for r in rows)} "
              + " ".join(f"{k}={f(k):.3g}" for k in keys if any(k in r for r in rows)))
