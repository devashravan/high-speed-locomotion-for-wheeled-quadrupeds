"""Aggregate s30: per model, passes per seed (out of the cases run), per group, worst cases, failure reasons."""
import csv, glob, os, statistics as st
from collections import Counter, defaultdict
O = os.path.expanduser("~/rith_wheeltest/velsweep/s30")
M = ["m36b", "m38", "m38a"]
D = {}
for m in M:
    rows = []
    for f in sorted(glob.glob(f"{O}/{m}/k*/summary.csv")):
        k = int(f.split("/k")[1].split("/")[0])
        for r in csv.DictReader(open(f)):
            r["k"] = k; rows.append(r)
    D[m] = rows
for m in M:
    R = D[m]; per = defaultdict(lambda: [0, 0])
    for r in R:
        per[r["k"]][0] += r["result"] == "PASS"; per[r["k"]][1] += 1
    p = [a for a, b in per.values()]; n = [b for a, b in per.values()]
    print(f"{m}: seeds {len(per)} runs {len(R)} pass {sum(p)} ({100*sum(p)/max(1,len(R)):.1f}%)  per seed {st.mean(p):.2f} +- {st.pstdev(p):.2f} of {set(n)}  min {min(p)} max {max(p)}")
print("\ngroup pass rates")
G = sorted({r["group"] for m in M for r in D[m]})
for g in G:
    print(g, "  ".join(f"{m} {sum(r['result']=='PASS' for r in D[m] if r['group']==g)}/{sum(r['group']==g for r in D[m])}" for m in M))
print("\ncases failing in any model (fails out of 30)")
cases = sorted({(r["group"], r["name"]) for m in M for r in D[m]})
fc = {m: Counter((r["group"], r["name"]) for r in D[m] if r["result"] != "PASS") for m in M}
for c in cases:
    if any(fc[m][c] for m in M):
        print(f"{c[0]}/{c[1]:28s}", "  ".join(f"{m} {fc[m][c]:2d}" for m in M))
print("\nfailure reasons")
for m in M:
    print(m, Counter((r.get("reason") or r.get("end_reason") or "?")[:40] for r in D[m] if r["result"] != "PASS").most_common(8))
print("\nmean dash time / cot (passing runs with values)")
for m in M:
    dt = [float(r["dash_time_s"]) for r in D[m] if r.get("dash_time_s") not in (None, "", "nan")]
    ct = [float(r["cot"]) for r in D[m] if r.get("cot") not in (None, "", "nan")]
    print(m, f"dash {st.mean(dt):.2f} s (n {len(dt)})" if dt else "", f"cot {st.mean(ct):.3f} (n {len(ct)})" if ct else "")
# paired per-seed differences
import math
for a, b in (("m38a", "m38"), ("m38a", "m36b"), ("m38", "m36b")):
    pa = {k: 0 for k in range(30)}; pb = dict(pa)
    for r in D[a]: pa[r["k"]] += r["result"] == "PASS"
    for r in D[b]: pb[r["k"]] += r["result"] == "PASS"
    d = [pa[k] - pb[k] for k in pa]
    sd = st.stdev(d) if len(d) > 1 else 0
    print(f"{a} - {b}: mean {st.mean(d):+.2f} per seed, t {st.mean(d)/(sd/math.sqrt(len(d))) if sd else float('nan'):.2f}, seeds better/equal/worse {sum(x>0 for x in d)}/{sum(x==0 for x in d)}/{sum(x<0 for x in d)}")
