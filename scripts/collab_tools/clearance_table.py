"""Sprint time against the smallest gap between any two robot parts, per checkpoint (evaluator metrics.json).

    python clearance_table.py <dir> [<dir> ...]         e.g. speed/ll_stab2_250 speed/ll_measfast_{25,100,174}

Per run: finish time, held speed, the smallest clearance over the run [cm] (negative = the parts overlapped) and
which pair it was, the self-collision time, and the same-side wheel pairs' contact samples."""
import json
import os
import sys

for d in sys.argv[1:]:
    try:
        J = json.load(open(os.path.join(d, "metrics.json")))
        m, c = J["metrics"], J.get("contacts") or {}
        t = m.get("run_time_s")
        print(f"{os.path.basename(d.rstrip('/')):26s} time {t if t is None else round(t, 2)!s:>6s}  held {m.get('vx_held', float('nan')):5.2f}  "
              f"min clearance {100 * m['min_clearance_m']:+5.1f} cm  ({c.get('min_clearance_pair')})  "
              f"self-collision {m.get('self_collision_s', 0.0):.3f} s  fell {m.get('fell')}  {c.get('self_pairs') or ''}")
    except Exception as e:
        print(f"{os.path.basename(d.rstrip('/')):26s} n/a ({type(e).__name__})")
