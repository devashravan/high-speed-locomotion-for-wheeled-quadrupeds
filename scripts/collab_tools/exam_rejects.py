"""Why speed-exam runs were rejected. Usage: python exam_rejects.py <exam_dir>"""
import json
import os
import sys

O = sys.argv[1]
for L in ("linear", "measured"):
    for s in range(40):
        d = os.path.join(O, f"{L}_s{s}")
        try:
            m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
        except Exception:
            print(L, s, "no record")
            continue
        why = []
        if m.get("fell"):
            why.append(f"fell ({m.get('fall_cause')})")
        if m.get("self_collision"):
            why.append(f"self-contact {m.get('self_collision_s', 0):.3f} s")
        if (m.get("run_time_s") or 0) < 7.9:
            why.append(f"short {m.get('run_time_s')}")
        if abs(m.get("lateral_peak_m") or 0.0) > 2.0:
            why.append(f"lateral {m.get('lateral_peak_m'):.2f} m")
        if why:
            print(L, "seed", s, "friction", round(0.60 + 0.01 * s, 2), "->", "; ".join(why))
