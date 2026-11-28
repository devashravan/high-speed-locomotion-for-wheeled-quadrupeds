"""Combined-condition safety screening (ChatGPT Round 82, P2), dash at the declared max, 1 s stand, obs-noise 1, noise seeds
0-1 (a third on failure), judge-style evaluator, measured law, line hold:
  R1 10 kg centred; R2 10 kg corner COM shift (+7, +7, +14 cm, the battery's m10_corner); R3 R2 + friction 0.4;
  R4 R3 + 20 ms latency; R5 R4 + 3 x 250 N lateral pushes; R6 R4 on 8 cm uneven terrain.
Failure classes recorded separately: fall, self-contact, body (non-wheel) ground contact, timeout / stall (no 100 m),
min clearance, leg saturation. Usage (Mars): combined_safety.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
BASE = ["--cmd-vel", "max", "0", "0", "--distance", "100", "--duration", "40", "--heading-hold", "line", "--settle-s", "1",
        "--payload-kg", "10"]
CORNER = ["--com-shift", "0.07", "0.07", "0.14"]
CASES = {"R1": [], "R2": CORNER, "R3": CORNER + ["--friction", "0.4"],
         "R4": CORNER + ["--friction", "0.4", "--latency-ms", "20"],
         "R5": CORNER + ["--friction", "0.4", "--latency-ms", "20", "--push-force", "250", "--push-dur", "0.1",
                         "--push-count", "3", "--push-side", "alternate"],
         "R6": CORNER + ["--friction", "0.4", "--latency-ms", "20", "--terrain", "uneven", "--terrain-height", "0.08"]}


def run(lab, pol, case, ns):
    out = os.path.join(OUT, f"{lab}_{case}_n{ns}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", case, "--leg-curve", "measured", "--no-plot",
               "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--out", out] + BASE + CASES[case]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    except Exception:                                       # noqa: BLE001
        return lab, case, ns, None
    return lab, case, ns, dict(fell=m["fell"], self=m["self_collision"], body=m["body_contact"],
                               done=bool(m.get("completed")), t100=m.get("dash_time_s") or np.nan,
                               clear=1000 * (m["min_clearance_m"] if m["min_clearance_m"] is not None else np.nan), legsat=m["leg_sat_frac"], pitch=m["pitch_peak_deg"],
                               roll=m["roll_peak_deg"], lat=m["lateral_peak_m"])


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, c, ns) for lab, pol in POL.items() for c in CASES for ns in (0, 1)]
with cf.ThreadPoolExecutor(6) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
bad = [(lab, c) for lab, c, ns, r in done if r and (r["fell"] or r["self"] or r["body"] or not r["done"])]
if bad:                                                     # a third seed for any failing cell
    with cf.ThreadPoolExecutor(6) as ex:
        done += [f.result() for f in [ex.submit(run, lab, POL[lab], c, 2) for lab, c in sorted(set(bad))]]
res = {}
for lab, c, ns, r in done:
    if r:
        res.setdefault(lab, {}).setdefault(c, []).append(r)
for lab, g in res.items():
    print(f"== {lab}")
    for c in CASES:
        rows = g.get(c, [])
        f = lambda k: np.nanmean([r[k] for r in rows]) if rows else np.nan     # noqa: E731
        print(f"  {c}: n={len(rows)} fell={sum(r['fell'] for r in rows)} self={sum(r['self'] for r in rows)} "
              f"body={sum(r['body'] for r in rows)} not_done={sum(not r['done'] for r in rows)} t100={f('t100'):.2f} "
              f"clear_min={min(r['clear'] for r in rows) if rows else np.nan:.1f} legsat={f('legsat'):.2f} "
              f"pitch={f('pitch'):.1f} roll={f('roll'):.1f} lat_peak={f('lat'):.2f}")
