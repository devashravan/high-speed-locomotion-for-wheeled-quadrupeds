"""Flat panel: trained checkpoints (ckpt_flat.json) against m17a (spanel_step2.json), mean of seeds 0-2."""
import json, os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(H, "spanel_step2.json")))["m17a"]["runs"]
ck = json.load(open(os.path.join(H, "ckpt_flat.json")))
groups = {"m17a": base}
for tag, r in zip(ck["tags"], ck["runs"]):
    groups.setdefault(tag, []).append(r)
ROWS = [("dash0", "peak"), ("dash0", "time"), ("dash0", "smooth"), ("dash0", "dip"), ("dash0", "clr"), ("dash20", "peak"),
        ("dash20", "time"), ("dash20", "clr"), ("push", "push_lat"), ("push", "clr"), ("brake", "stop_m"), ("brake", "smooth"),
        ("uneven", "time"), ("uneven", "clr"), ("turn", "wz")]
print(f"{'cell':7s} {'metric':9s} " + " ".join(f"{g:>16s}" for g in groups) + "   (mean / worst seed)")
for c, k in ROWS:
    line = f"{c:7s} {k:9s} "
    for g, rr in groups.items():
        v = np.array([r.get(k, np.nan) for r in rr if r["cell"] == c], dtype=float)
        worst = v.min() if k in ("peak", "clr", "wz") else v.max()
        line += f" {v.mean():7.3f} / {worst:6.3f}"
    print(line)
for g, rr in groups.items():
    print(g, "failures:", [(r["cell"], r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "not done") for r in rr if not r["ok"]] or "none")
