"""Step 2 report: per-seed numbers for m17a and the hand point, seed spread, and the noise floor for the screen.
Usage: python spreport.py [spanel_step2.json]"""
import json, os, sys
import numpy as np

f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "spanel_step2.json")
R = json.load(open(f))
ROWS = [("dash0", "smooth"), ("dash0", "smooth_calf"), ("dash0", "smooth_thigh"), ("dash0", "gap_calf"), ("dash0", "gap_thigh"),
        ("dash0", "dtau"), ("dash0", "peak"), ("dash0", "time"), ("dash0", "dip"), ("dash0", "clr"),
        ("dash20", "smooth"), ("dash20", "peak"), ("dash20", "time"), ("dash20", "clr"),
        ("push", "push_lat"), ("push", "push_vmin"), ("push", "clr"), ("brake", "smooth"), ("brake", "stop_m"),
        ("brake", "brake_pitch"), ("uneven", "time"), ("uneven", "clr"), ("turn", "smooth"), ("turn", "wz")]
print(f"{'cell':7s} {'metric':13s} | {'m17a s0 s1 s2':26s} {'mean':>7s} {'sd':>6s} | {'hand s0 s1 s2':26s} {'mean':>7s} {'sd':>6s} | diff  diff/sd")
for cell, k in ROWS:
    line = f"{cell:7s} {k:13s} |"
    mm = []
    for nm in ("m17a", "hand"):
        rr = sorted([r for r in R[nm]["runs"] if r["cell"] == cell], key=lambda r: r["seed"])
        v = np.array([r.get(k, np.nan) for r in rr], dtype=float)
        mm.append((v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan))
        line += " " + " ".join(f"{x:8.3f}" for x in v) + f" {v.mean():7.3f} {mm[-1][1]:6.3f} |"
    sd = np.sqrt((mm[0][1] ** 2 + mm[1][1] ** 2) / 2)
    line += f" {mm[1][0] - mm[0][0]:+6.3f} {(mm[1][0] - mm[0][0]) / sd if sd > 0 else np.nan:+5.1f}"
    print(line)
for nm in ("m17a", "hand"):
    bad = [(r["cell"], r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "not reached") for r in R[nm]["runs"] if not r["ok"]]
    print(nm, "failures:", bad or "none")
