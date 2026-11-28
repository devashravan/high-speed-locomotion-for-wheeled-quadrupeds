"""Per-case instantaneous peaks (evaluator metrics vx_peak / speed_peak) for a battery folder (deva_sweep layout,
metrics.json at any depth). Prints the top N cases by vx_peak plus the flat dash for reference.
Usage: case_peaks.py <battery_dir> [N]"""
import glob
import json
import os
import sys

root, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
rows = []
for f in glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True):
    try:
        m = json.load(open(f))["metrics"]
    except Exception:                                       # noqa: BLE001
        continue
    rows.append((m.get("vx_peak") or 0.0, m.get("speed_peak") or 0.0, m.get("vx_held") or 0.0, bool(m.get("fell")),
                 os.path.relpath(os.path.dirname(f), root)))
rows.sort(reverse=True)
print(f"{root}: {len(rows)} cases")
for vp, sp, vh, fell, name in rows[:n]:
    print(f"  vx_peak {vp:5.2f}  speed_peak {sp:5.2f}  held {vh:5.2f}  fell {fell!s:5s}  {name}")
for vp, sp, vh, fell, name in rows:
    if "dash_flat" in name:
        print(f"  [flat dash] vx_peak {vp:5.2f}  speed_peak {sp:5.2f}  held {vh:5.2f}  {name}")
