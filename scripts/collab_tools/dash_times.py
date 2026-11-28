"""Finish times of evaluator runs grouped by label: dirs named <prefix><label>_<seed>.
Usage: python dash_times.py <dir prefix> <label> [...]      e.g. dash_times.py speed/mx_ f_a25_e25 f_a25_e174"""
import glob
import json
import statistics
import sys

prefix, labels = sys.argv[1], sys.argv[2:]
for lab in labels:
    row, vals = [], []
    for d in sorted(glob.glob(f"{prefix}{lab}_[0-9]*")):
        if d.endswith(".log"):
            continue
        try:
            m = json.load(open(d + "/metrics.json"))["metrics"]
        except Exception as e:
            row.append(f"ERR({type(e).__name__})")
            continue
        ok = m.get("completed") and not m.get("fell") and not m.get("self_collision")
        if ok:
            vals.append(float(m["run_time_s"]))
            row.append(f"{m['run_time_s']:.2f}")
        else:
            row.append("FAIL")
    med = f"median {statistics.median(vals):.2f}" if vals else "no clean run"
    print(f"{lab:16s} {med:14s} | " + "  ".join(row))
