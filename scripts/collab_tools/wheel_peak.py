"""Physics-step wheel speed from stop_eval runs (Codex review 105): per label, evaluator metrics wheel_speed_peak
(max over physics steps, all wheels) and wheel_over_max_frac (share of profile ticks with any wheel > 40 rad/s),
dash empty, derating off, mean / max over seeds. Usage: wheel_peak.py <stops_dir> <label> [...]"""
import glob
import json
import sys

import numpy as np

S = sys.argv[1]
print("label      | wheel_speed_peak mean / max (physics step) | any wheel > 40 share (mean of seeds)")
for lab in sys.argv[2:]:
    pk, ov = [], []
    for d in sorted(glob.glob(f"{S}/{lab}_dash0_d0_s*")):
        m = json.load(open(f"{d}/metrics.json"))["metrics"]
        pk.append(float(m["wheel_speed_peak"]))
        ov.append(float(m["wheel_over_max_frac"]))
    if pk:
        print(f"{lab:10s} | {np.mean(pk):6.2f} / {np.max(pk):6.2f}                          | {100 * np.mean(ov):5.1f} %")
