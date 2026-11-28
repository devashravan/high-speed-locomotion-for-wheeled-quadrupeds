"""Mars side (28 Nov, Codex 164): paired mechanical cost of transport of two battery runs. Only runs that BOTH policies
passed and that have a finite cot in both summary.csv files are compared (a failed run can still carry a finite cot).
Per group: count, mean cot of each, mean of the per-run ratio a / b. cot = sum |tau * dq| dt / (m g distance), so it is
mechanical work at the joints, not electrical energy.
Usage: cot_pair.py <deva_sweep dir> <label a> <label b>"""
import csv
import math
import os
import sys

root, la, lb = sys.argv[1:4]


def load(lab):
    out = {}
    for r in csv.DictReader(open(os.path.join(root, lab, "summary.csv"), encoding="utf-8")):
        try:
            c = float(r.get("cot") or "nan")
        except ValueError:
            c = float("nan")
        out[(r["group"], r["name"], r["seed"])] = (r["result"] == "PASS", c)
    return out


A, B = load(la), load(lb)
by = {}
for k in sorted(set(A) & set(B)):
    if A[k][0] and B[k][0] and math.isfinite(A[k][1]) and math.isfinite(B[k][1]) and B[k][1] > 0:
        by.setdefault(k[0], []).append((A[k][1], B[k][1]))
        by.setdefault("all", []).append((A[k][1], B[k][1]))
print(f"paired cot  a = {la}   b = {lb}")
print("grp   n | cot a   cot b | mean of a / b")
for g in sorted(by):
    v = by[g]
    print(f"{g:4s} {len(v):3d} | {sum(a for a, _ in v) / len(v):5.3f}  {sum(b for _, b in v) / len(v):5.3f} | "
          f"{sum(a / b for a, b in v) / len(v):5.3f}")
