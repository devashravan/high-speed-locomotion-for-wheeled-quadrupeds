"""Pitch direction of loaded falls (positive pitch = nose down: pitch = asin(-R[2,0]) in the evaluator).
Usage: python pitch_dir.py <sweep_dir> [prefix ...]"""
import json
import os
import sys

d = sys.argv[1]
prefixes = sys.argv[2:] or [""]
for n in sorted(os.listdir(d)):
    p = os.path.join(d, n, "metrics.json")
    if not os.path.isfile(p) or not any(n.startswith(x) for x in prefixes):
        continue
    m = json.load(open(p))["metrics"]
    print(f"{n:18s} fell {int(bool(m.get('fell')))} cause {str(m.get('fall_cause')):12s} "
          f"pitch_peak {m.get('pitch_peak_deg', float('nan')):6.1f} pitch_mean {m.get('pitch_mean_deg', float('nan')):6.1f} "
          f"t {m.get('run_time_s', float('nan')):.2f}")
