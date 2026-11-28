"""Which geoms collide under 30 ms delay, and when? For each label (6 seeds, speed/b1_ft/<label>_l<lat>_p0_s*):
pair counts from metrics.json contacts.self_pairs (summed over seeds), runs with each pair, first-contact time, the
share of contact ticks in the launch (first 3 s after the command) vs the steady sprint, and per-run minimum same-side
wheel-centre distance is not available here (no FK): contact samples only.
Usage: b1_pairs.py <dir> <lat> <label> [...]"""
import glob
import json
import sys
from collections import Counter

import numpy as np

D, lat = sys.argv[1], sys.argv[2]
for lab in sys.argv[3:]:
    tot, runs, first, launch, steady, vx_at = Counter(), Counter(), [], 0, 0, []
    n = 0
    for p in sorted(glob.glob(f"{D}/{lab}_l{lat}_p0_s*")):
        try:
            j = json.load(open(f"{p}/metrics.json")); z = np.load(f"{p}/timeseries.npz")
        except Exception:                                      # noqa: BLE001
            continue
        n += 1
        pairs = (j.get("contacts") or {}).get("self_pairs") or {}
        for k, v in pairs.items():
            tot[k] += int(v); runs[k] += 1
        c = z["self_contacts"] > 0
        t = z["t"]; cmd = z["cmd_vx"]
        t0 = float(t[np.argmax(cmd > 0.1)]) if (cmd > 0.1).any() else 0.0
        if c.any():
            i = int(np.argmax(c)); first.append(float(t[i]) - t0); vx_at.append(float(z["vx"][i]))
            launch += int((c & (t - t0 < 3.0)).sum()); steady += int((c & (t - t0 >= 3.0)).sum())
    print(f"=== {lab} at {lat} ms: {n} runs; contact ticks in launch (first 3 s) {launch}, later {steady}; "
          f"first contact after the command (s): {' '.join(f'{x:.2f}' for x in first) or '-'}; "
          f"vx then: {' '.join(f'{x:.1f}' for x in vx_at) or '-'}")
    for k, v in tot.most_common(8):
        print(f"    {k:55s} samples {v:6d}  in {runs[k]}/{n} runs")
