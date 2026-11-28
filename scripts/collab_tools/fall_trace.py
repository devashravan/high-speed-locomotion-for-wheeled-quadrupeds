"""Obstacle-fall diagnosis (25 Nov). (1) Count E-group falls / self-collisions per battery label over 3 noise seeds.
(2) Trace runs around a progress point: 0.1 s samples of progress, vx, cmd, pitch, roll, base height, leg saturation,
self/body contacts, for a falling run and comparison runs at the same progress.
Usage: fall_trace.py <deva_sweep> count <label_stem> [...]           (label_stem e.g. w2a_469_c55 -> _n{0,1,2}_measured)
       fall_trace.py <deva_sweep> trace <progress_m> <run_dir> [...]  (run_dir relative to deva_sweep)"""
import csv
import os
import sys

import numpy as np

root, mode = sys.argv[1], sys.argv[2]
if mode == "count":
    for stem in sys.argv[3:]:
        fall = col = tot = 0
        where = []
        for s in (0, 1, 2):
            f = os.path.join(root, f"{stem}_n{s}_measured", "summary.csv")
            for r in csv.DictReader(open(f)):
                if r["group"] != "E":
                    continue
                tot += 1
                why = r["reason"]
                if "fell" in why:
                    fall += 1
                    where.append(f"n{s}:{r['name']}_s{r['seed']}@{why.split('at ')[-1].split(';')[0]}")
                if "self-collision" in why:
                    col += 1
        print(f"{stem:16s} E runs {tot}: falls {fall}, self-collision {col}  | {', '.join(where)}")
    sys.exit()

p0 = float(sys.argv[3])
for rd in sys.argv[4:]:
    z = np.load(os.path.join(root, rd, "timeseries.npz"))
    t, pr = z["t"], z["progress"]
    k = int(np.argmin(np.abs(pr - p0)))
    i0, i1 = max(0, k - int(1.5 / 0.02)), min(len(t), k + int(0.6 / 0.02))
    print(f"--- {rd}  (closest progress {pr[k]:.2f} m at t {t[k]:.2f} s, run ends t {t[-1]:.2f})")
    print("   t    prog    vx   cmd  pitch  roll  height legsat%  selfc bodyc")
    for i in range(i0, i1, 5):
        sc = z["self_contacts"][i] if z["self_contacts"].ndim == 1 else z["self_contacts"][i].sum()
        bc = z["body_contacts"][i] if z["body_contacts"].ndim == 1 else z["body_contacts"][i].sum()
        ls = z["leg_sat"][i] if z["leg_sat"].ndim == 1 else z["leg_sat"][i].mean()
        print(f"{t[i]:6.2f} {pr[i]:6.2f} {z['vx'][i]:5.2f} {z['cmd_vx'][i]:5.2f} {np.degrees(z['pitch'][i]):6.1f} "
              f"{np.degrees(z['roll'][i]):5.1f} {z['height'][i]:6.3f} {100 * float(ls):6.0f} {float(sc):6.0f} {float(bc):5.0f}")
