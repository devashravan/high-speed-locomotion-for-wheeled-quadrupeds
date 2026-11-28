"""Paired group-E comparison over noise seeds 0-9 (26 Nov): for each policy, falls / self-contacts / passes; for each
non-reference policy, discordant pairs vs the first (reference) and an exact two-sided McNemar p on 'bad' outcomes
(fell or self-collision). Reads <root>/e10_<label>_n<s>_measured/summary.csv. Usage: e10_cmp.py <root> <ref> <label>..."""
import csv
import os
import sys
from math import comb

R, LABS = sys.argv[1], sys.argv[2:]


def outcomes(lab):
    out = {}
    for s in range(10):
        f = os.path.join(R, f"e10_{lab}_n{s}_measured", "summary.csv")
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f)):
            if r["group"] == "E":
                out[(s, r["name"], r["seed"])] = ("fell" in r["reason"], "self-collision" in r["reason"])
    return out


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


res = {lab: outcomes(lab) for lab in LABS}
ref = LABS[0]
for lab in LABS:
    o = res[lab]
    n = len(o)
    fell = sum(v[0] for v in o.values())
    sc = sum(v[1] for v in o.values())
    bad = sum(v[0] or v[1] for v in o.values())
    line = f"{lab:12s} runs {n:3d}  falls {fell:3d}  self-contact {sc:3d}  bad {bad:3d}"
    if lab != ref:
        keys = set(o) & set(res[ref])
        b = sum((o[k][0] or o[k][1]) and not (res[ref][k][0] or res[ref][k][1]) for k in keys)
        c = sum(not (o[k][0] or o[k][1]) and (res[ref][k][0] or res[ref][k][1]) for k in keys)
        line += f"  | vs {ref}: worse {b}, better {c}, McNemar p {mcnemar(b, c):.3f}"
    print(line)
by_case = {}
for lab in LABS:
    for (s, name, sd), v in res[lab].items():
        by_case.setdefault(name, {}).setdefault(lab, 0)
        by_case[name][lab] += int(v[0] or v[1])
print("bad outcomes per case:", " ".join(LABS))
for name in sorted(by_case):
    print(f"  {name:22s}", " ".join(f"{by_case[name].get(l, 0):3d}" for l in LABS))
