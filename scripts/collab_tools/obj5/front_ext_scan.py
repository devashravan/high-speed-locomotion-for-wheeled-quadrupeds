"""Front-knee EXTENSION overspeed vs the wheel-gap dip, over every laptop 0 ms dash log (rt_runs/<arm>/subon_w3*_l0_s*):
max front calf extension speed (rad/s, physics rate), number of physics steps above the no-load 12.17, max calf angle
(straight stop -0.86), whole-run gap from metrics. Arms with any front-calf overspeed are printed in full."""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
rows = []
for d in sorted(glob.glob(os.path.join(H, "rt_runs", "*", "subon_w3*_l0_s*"))):
    sp = os.path.join(d, "sub.npz")
    if not os.path.exists(sp):
        continue
    try:
        s = np.load(sp)
        dq, q = s["dq"][:, [2, 6]], s["q"][:, [2, 6]]
        g = json.load(open(os.path.join(d, "metrics.json"))).get("metrics", {}).get("wheel_gap_min_mm", float("nan"))
    except Exception:  # noqa: BLE001
        continue
    rows.append((os.path.relpath(d, os.path.join(H, "rt_runs")), float(dq.max()), int((dq > 12.17).sum()), float(q.max()), g))
over = [r for r in rows if r[2] > 0]
print(f"{len(rows)} runs, {len(over)} with front-calf extension above 12.17 rad/s")
for r in sorted(rows, key=lambda r: r[4])[:15]:
    print(f"  {r[0]:40s} max ext {r[1]:5.1f} rad/s  steps>12.17 {r[2]:4d}  max calf {r[3]:+.2f}  gap {r[4]:6.1f}")
gaps_over = [r[4] for r in over]; gaps_ok = [r[4] for r in rows if r[2] == 0]
print("gap mean / min with overspeed: %.1f / %.1f | without: %.1f / %.1f" % (np.mean(gaps_over) if gaps_over else np.nan,
      np.min(gaps_over) if gaps_over else np.nan, np.mean(gaps_ok), np.min(gaps_ok)))
