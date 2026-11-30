"""Paired obstacle comparison of two models over noise seeds (30 Nov). The step course's three sub-runs are one and the
same run (identical terrain), so it is counted once: 16 independent cases per noise seed.
Usage: python obst_pair.py <labelA> <labelB> <egj file> [<egj file> ...]   (A = reference, B = candidate)"""
import collections
import re
import sys

import numpy as np

A, B = sys.argv[1], sys.argv[2]
res = collections.defaultdict(dict)          # res[label][(seed, terrain, sub)] = "pass" | "self" | "fall" | "stuck"
TERR = ("uneven_4cm", "uneven_8cm", "bars_10cm", "blocks_10cm", "step_10cm", "mixed")
for fn in sys.argv[3:]:
    cur = ns = None
    for ln in open(fn, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*egj_(\S+?)_nz(\d+)_measured\s+(\d+)/(\d+)", ln)
        if m:
            cur, ns = m.group(1), int(m.group(2))
            for t in TERR:
                for s in range(3):
                    res[cur].setdefault((ns, t, s), "pass")
            continue
        m = re.match(r"\s*E,(\w+),(\d+),FAIL,(.*)", ln)
        if m and cur is not None:
            kind = "fall" if "fell" in m.group(3) else ("stuck" if "stuck" in m.group(3) else "self")
            res[cur][(ns, m.group(1), int(m.group(2)))] = kind
keys = sorted(k for k in set(res[A]) & set(res[B]) if not (k[1] == "step_10cm" and k[2] > 0))
seeds = sorted({k[0] for k in keys})
pa = {s: sum(res[A][k] == "pass" for k in keys if k[0] == s) for s in seeds}
pb = {s: sum(res[B][k] == "pass" for k in keys if k[0] == s) for s in seeds}
d = np.array([pb[s] - pa[s] for s in seeds], float)
n = len(keys)
print(f"{len(seeds)} noise seeds x 16 independent cases = {n}")
print(f"{A}: {sum(pa.values())} pass ({100*sum(pa.values())/n:.1f} %) | {B}: {sum(pb.values())} pass ({100*sum(pb.values())/n:.1f} %)")
print("per seed", A, [pa[s] for s in seeds]); print("per seed", B, [pb[s] for s in seeds])
lost = sum(res[A][k] == "pass" and res[B][k] != "pass" for k in keys); won = sum(res[A][k] != "pass" and res[B][k] == "pass" for k in keys)
print(f"cases newly lost by {B}: {lost}, newly passed: {won}")
rng = np.random.default_rng(0)
bs = np.array([rng.choice(d, len(d)).mean() for _ in range(20000)])
flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(20000)])
print(f"paired difference per seed ({B} - {A}): mean {d.mean():+.2f} of 16, sd {d.std(ddof=1):.2f}, 95 % bootstrap interval {np.percentile(bs,2.5):+.2f} .. {np.percentile(bs,97.5):+.2f}, sign-flip p (two-sided) {np.mean(np.abs(flips) >= abs(d.mean()) - 1e-12):.3f}")
for lab in (A, B):
    c = collections.Counter(res[lab][k] for k in keys)
    bt = {t: sum(res[lab][k] == "pass" for k in keys if k[1] == t) for t in TERR}
    nt = {t: sum(1 for k in keys if k[1] == t) for t in TERR}
    print(f"{lab}: falls {c['fall']}, stuck {c['stuck']}, self-contacts {c['self']} | pass by terrain " + ", ".join(f"{t} {bt[t]}/{nt[t]}" for t in TERR))
