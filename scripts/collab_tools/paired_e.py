"""Paired obstacle comparison over 10 noise seeds (25 Nov, ChatGPT Round 87 item 2): for every (noise seed, case, sub-seed)
of group E, fall / self-collision outcome of policy A vs B; discordant counts and an exact two-sided McNemar p.
Seeds 0-2 from the full batteries (<stem>_n<s>_measured), 3-9 from the E-only runs (e_<short>_n<s>_measured)."""
import csv
import os
import sys
from math import comb

R = sys.argv[1]
POL = {"a395": "fin_a20g_c55", "cal": "cal_c55", "w2a": "w2a_469_c55", "w3a": None}


def outcomes(p):
    out = {}
    for s in range(10):
        f = (os.path.join(R, f"{POL[p]}_n{s}_measured", "summary.csv") if s < 3 and POL.get(p)
             else os.path.join(R, f"e_{p}_n{s}_measured", "summary.csv"))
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


O = {p: outcomes(p) for p in {q for x in (sys.argv[2:] or ["w2a:a395", "w2a:cal", "cal:a395"]) for q in x.split(":")}}
for a, b in [tuple(x.split(":")) for x in (sys.argv[2:] or ["w2a:a395", "w2a:cal", "cal:a395"])]:
    keys = sorted(set(O[a]) & set(O[b]))
    for i, what in ((0, "fall"), (1, "self-collision")):
        only_a = sum(O[a][k][i] and not O[b][k][i] for k in keys)
        only_b = sum(O[b][k][i] and not O[a][k][i] for k in keys)
        both = sum(O[a][k][i] and O[b][k][i] for k in keys)
        print(f"{a} vs {b} ({len(keys)} paired runs) {what:15s}: {a}-only {only_a:2d}  {b}-only {only_b:2d}  both {both:2d}"
              f"  | totals {a} {only_a + both}, {b} {only_b + both}  | McNemar p {mcnemar(only_a, only_b):.2f}")
    per = {}
    for k in keys:
        if O[a][k][0] != O[b][k][0]:
            per.setdefault(k[1], [0, 0])[0 if O[a][k][0] else 1] += 1
    print(f"   discordant falls by case ({a}-only / {b}-only): " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in sorted(per.items())))
