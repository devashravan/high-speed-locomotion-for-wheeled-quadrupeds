"""Score the team sweep (teammate D's eval_scenario_dhav1w.sh, 114 runs) without the payload cases above 10 kg (the team lead 24 Nov: the PS
envelope is up to 10 kg): drop group C m15_*, m20_*, m25_* (21 runs) -> 93 runs.
Usage: sweep93.py <deva_sweep dir> [label ...]   (default: every label with a summary.csv)
Prints pass / total per label overall and per group, plus the failing case names."""
import csv
import os
import sys
from collections import defaultdict

root = sys.argv[1]
labels = sys.argv[2:] or sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "summary.csv")))
heavy = ("m15_", "m20_", "m25_")
for lab in labels:
    rows = list(csv.DictReader(open(os.path.join(root, lab, "summary.csv"), encoding="utf-8")))
    keep = [r for r in rows if not (r["group"] == "C" and r["name"].startswith(heavy))]
    by = defaultdict(lambda: [0, 0])
    for r in keep:
        by[r["group"]][1] += 1
        by[r["group"]][0] += r["result"] == "PASS"
    ok = sum(v[0] for v in by.values())
    groups = " ".join(f"{g} {v[0]}/{v[1]}" for g, v in sorted(by.items()))
    fails = sorted({f"{r['group']}:{r['name']}" for r in keep if r["result"] != "PASS"})
    print(f"{lab:28s} {ok:3d}/{len(keep)}  ({groups})  all114: {sum(r['result'] == 'PASS' for r in rows)}/{len(rows)}")
    print(f"{'':28s} fails: {', '.join(fails)}")
