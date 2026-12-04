"""Per-run dash metrics for the launch screen: completed / fell, self-contact pairs, peak, 100 m, split 25 m, accel t90,
pitch peak, min wheel gap if logged. Usage: python gl_metrics.py [arms...] (default g1 m26 gl0 gl10 gl20)"""
import json, os, sys

BASE = r"D:\inter iit\collab\obj5\rt_runs"
arms = sys.argv[1:] or ["id", "m14", "g1", "m26", "gl0", "gl10", "gl20"]
print("  arm    run                 done fell selfc  peak   100m   25m   t90  pitch_pk")
for a in arms:
    for L in (0, 20):
        for s in (0, 1, 2):
            p = os.path.join(BASE, a, f"subon_w34_l{L}_s{s}", "metrics.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            m, c = d["metrics"], d["contacts"]
            sc = len(c.get("self_pairs", {}))
            print(f"  {a:6s} W34 {L:2d} ms s{s}      {str(m['completed'])[0]}    {str(m['fell'])[0]}    {sc}   "
                  f"{m['vx_peak']:.3f} {m['dash_time_s']:6.2f} {m['split_25_s']:5.2f} {(m["accel_t90_s"] or float("nan")):5.2f}  {m['pitch_peak_deg']:+5.1f}")
