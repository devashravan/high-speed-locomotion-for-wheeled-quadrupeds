"""Lateral peak per run of a sweep case prefix (F = fell, S = self-contact, I = incomplete).
Usage: python lat_peaks.py <sweep_dir> <prefix> [...]   e.g. gate_stab2_250/bumps payC_v3.0"""
import glob
import json
import os
import sys

root = sys.argv[1]
for pre in sys.argv[2:]:
    out = []
    for f in sorted(glob.glob(os.path.join(root, pre + "_s*", "metrics.json"))):
        m = json.load(open(f))["metrics"]
        tag = ("F" if m.get("fell") else "") + ("S" if m.get("self_collision") else "") + \
              ("" if m.get("completed") else "I")
        out.append(f"{m.get('lateral_peak_m', float('nan')):+.1f}{tag}")
    print(f"{pre:12s} lateral peak m: {' '.join(out)}")
