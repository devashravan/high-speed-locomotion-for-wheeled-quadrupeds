"""One line per policy from the runs of tools/local_eval.sh.

    python local_table.py <label> <dir prefix>      dirs: <prefix>_dash, <prefix>_<u|p>_<35|45|60>

100 m: finish time of the standing dash at command 6.0 (FAIL if it fell, self-collided or did not finish).
Held: mean forward speed over seconds 4-8 of a constant command, unloaded (u) and with 10 kg (p). Fail closed, as
tools/track_table.py: a case counts only without a fall or self-collision and with a finite trace that covers the
whole window at the command; otherwise it prints INVALID."""
import json
import sys

import numpy as np

label, prefix = sys.argv[1], sys.argv[2]
try:
    m = json.load(open(prefix + "_dash/metrics.json"))["metrics"]
    ok = m.get("completed") and not m.get("fell") and not m.get("self_collision")
    dash = f"{m['run_time_s']:.2f}" if ok else "FAIL"
except Exception as e:
    dash = f"ERR({type(e).__name__})"
cells = []
for load in ("u", "p"):
    row = []
    for case, cmd in (("35", 3.5), ("45", 4.5), ("60", 6.0)):
        d = f"{prefix}_{load}_{case}"
        try:
            mm = json.load(open(d + "/metrics.json"))["metrics"]
            z = np.load(d + "/timeseries.npz")
            t, vx, cv = z["t"], z["vx"], z["cmd_vx"]
            start = t[np.nonzero(np.abs(cv - cmd) < 0.05)[0][0]]
            w = (t >= start + 4.0) & (t <= start + 8.0)
            good = (not mm.get("fell") and not mm.get("self_collision") and t[-1] >= start + 7.98 and w.sum() > 10
                    and bool(np.all(np.isfinite(vx[w]))) and bool(np.all(np.abs(cv[w] - cmd) < 0.05)))
            row.append(f"{vx[w].mean():.2f}" if good else "INVALID")
        except Exception as e:
            row.append(f"ERR({type(e).__name__})")
    cells.append(" / ".join(row))
print(f"{label:22s} 100 m {dash:>6s} s | held at 3.5 / 4.5 / 6.0: unloaded {cells[0]} | 10 kg {cells[1]}")
