"""Summary of dist_gate.sh v2, per case group (never pooled across operating conditions).
launch_st<settle>_c<cmd>: stand mean |vx|, RMS vx, max |pitch|, net displacement; peak pitch after onset (mean / median / p90 /
  max); time to 5 m/s after onset (median); falls.
bumps_<load>: falls, self-collisions, body contacts, completed, distance survived (mean), entry speed 17-20 m, speed 1 s before
  the final pitch divergence (falls), mean speed over the rough (completed); falls listed by terrain seed.
Usage: dist_sum.py <dgate dir>"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

rows = defaultdict(list)
for d in sorted(glob.glob(os.path.join(sys.argv[1], "launch_st*_s[0-9]*")) + glob.glob(os.path.join(sys.argv[1], "bumps_*_t*_s[0-9]*"))):   # v2 runs only
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "metrics.json")):
        continue
    base = os.path.basename(d)
    group = re.sub(r"(_t\d+)?_s\d+$", "", base)
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, vx, pitch = z["t"], z["vx"], np.degrees(z["pitch"])
    x = z["px"] - z["px"][0]
    r = {"fell": bool(m["fell"]), "self": bool(m["self_collision"]), "body": bool(m.get("body_contact", False)),
         "done": bool(m.get("completed", False)), "dist": float(x.max()), "terrain": re.search(r"_t(\d+)", base)}
    s = int(np.argmax(z["cmd_vx"] > 0.05))
    if group.startswith("launch"):
        pre = slice(0, s)
        r["stand_vx"] = float(np.abs(vx[pre]).mean())
        r["stand_rms"] = float(np.sqrt(np.mean(vx[pre] ** 2)))
        r["stand_pitch"] = float(np.abs(pitch[pre]).max())
        r["disp"] = float(np.hypot(z["px"][s] - z["px"][0], z["py"][s] - z["py"][0]))
        w = (t >= t[s]) & (t < t[s] + 3)
        r["peak"] = float(pitch[w].max())
        hit = np.flatnonzero((t >= t[s]) & (vx >= 5.0))
        r["t5"] = float(t[hit[0]] - t[s]) if hit.size else np.nan
    else:
        pre = (x >= 17) & (x < 20)
        r["entry"] = float(vx[pre].mean()) if pre.any() else np.nan
        if r["fell"]:
            ok = np.flatnonzero(np.abs(pitch) <= 20)
            i = min(int(ok[-1]) + 1, len(t) - 1) if ok.size else 0
            r["v_pre"] = float(vx[int(np.searchsorted(t, t[i] - 1.0))])
        if r["done"] and x.max() >= 60:
            r["rough_v"] = 40.0 / max(t[np.searchsorted(x, 60.0)] - t[np.searchsorted(x, 20.0)], 1e-6)
    rows[group].append(r)


def mean(rs, k):
    v = [r[k] for r in rs if k in r and np.isfinite(r[k])]
    return f"{np.mean(v):.2f}" if v else "-"


for g in sorted(rows):
    rs = rows[g]
    n = len(rs)
    falls, selfc, body = (sum(r[k] for r in rs) for k in ("fell", "self", "body"))
    line = f"dist {g:18s} n={n:2d} falls {falls}/{n} self {selfc}/{n} body {body}/{n}"
    if g.startswith("launch"):
        pk = np.array([r["peak"] for r in rs])
        line += (f" | stand |vx| {mean(rs, 'stand_vx')} rms {mean(rs, 'stand_rms')} |pitch|max {mean(rs, 'stand_pitch')} "
                 f"disp {mean(rs, 'disp')} m | peak mean {pk.mean():.1f} med {np.median(pk):.1f} p90 {np.percentile(pk, 90):.1f} "
                 f"max {pk.max():.1f} | t5 med {np.nanmedian([r['t5'] for r in rs]):.2f} s")
    else:
        by_t = defaultdict(int)
        for r in rs:
            if r["fell"] and r["terrain"]:
                by_t[r["terrain"].group(1)] += 1
        line += (f" | done {sum(r['done'] for r in rs)}/{n} dist {mean(rs, 'dist')} m entry {mean(rs, 'entry')} "
                 f"v_pre_tip {mean(rs, 'v_pre')} rough_v {mean(rs, 'rough_v')} | falls by terrain {dict(sorted(by_t.items()))}")
    print(line)
