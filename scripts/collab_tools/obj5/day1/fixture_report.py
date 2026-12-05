"""Day 1: read the fixture runs and print target-age statistics around the scripted events."""
import glob, json, os, sys
import numpy as np

D = sys.argv[1]
for n in ("sham", "lat6", "jump", "miss1", "miss2", "rand2"):
    f = glob.glob(os.path.join(D, n, "**", "timeseries.npz"), recursive=True)
    if not f:
        print(n, "no timeseries"); continue
    z = np.load(f[0]); t = z["t"]; age = z["tgt_age_ms"]; miss = z["tick_miss"]; lat = z["latency_ms"]
    m = json.load(open(glob.glob(os.path.join(D, n, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    tp = t - t[0]
    print(f"{n:6s} ticks {len(t)}  misses {int(miss.sum())}  age ms: median {np.median(age):.1f} max {age.max():.1f}  "
          f"lat set {sorted(set(np.round(lat, 1)))[:6]}  t100 {m.get('dash_time_s')}  peak {m.get('vx_peak'):.3f}  "
          f"gap {m.get('wheel_gap_min_mm')}")
    ev = np.flatnonzero((miss > 0) | (np.abs(np.diff(np.r_[lat[0], lat])) > 0))
    for i in ev[:4]:
        lo, hi = max(0, i - 1), min(len(t), i + 5)
        print("   t", np.round(t[lo:hi], 3).tolist(), "age", np.round(age[lo:hi], 1).tolist(), "miss", miss[lo:hi].tolist(),
              "lat", np.round(lat[lo:hi], 1).tolist())
