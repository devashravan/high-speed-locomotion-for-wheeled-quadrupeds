"""Aggregate corner_tq.txt per policy x group (stand / P c0 / P cFL / N none / V cFL per command).
Prints, for STEADY and LAST windows: mean FL hip / thigh / calf sat and use, mean of max sat over the other 9 leg
joints, >=3-wheel share, COM-inside share, loaded share FL FR RL RR; and the run outcomes."""
import re
import sys
from collections import defaultdict

import numpy as np

txt = open(sys.argv[1] if len(sys.argv) > 1 else "corner_tq.txt", encoding="utf-8", errors="replace").read().splitlines()
pol, cur, rows = None, None, defaultdict(lambda: {"out": [], "STEADY": [], "LAST": []})
for line in txt:
    m = re.match(r"#+ (\S+)", line)
    if m:
        pol = m.group(1)
        continue
    m = re.match(r"(\S+)\s+(\S+)\s+(ok|fell|self|body)\s+at\s+(-?[\d.]+) m", line)
    if m:
        name = m.group(2)
        parts = name.split("__")
        grp = parts[0] + ("_" + parts[1] if parts[0] == "V" else "") + "_" + (parts[2] if parts[0] == "V" else parts[1])
        cur = (pol, grp)
        rows[cur]["out"].append(f"{m.group(3)}@{float(m.group(4)):.0f}")
        continue
    m = re.match(r"\s+(STEADY|LAST)\s+sat/use\s+(.*)", line)
    if m and cur:
        body = m.group(2)
        su = [tuple(map(float, x.split("/"))) for x in re.findall(r"(\d+\.\d+/\d+\.\d+)", body.split("|")[0])]
        rec = {"su": su}
        if "|" in body:
            s = body.split("|")[1]
            g = re.search(r">=3 wheels ([\d.]+)\s+COM inside ([\d.]+).*loaded share ([\d. ]+)", s)
            if g:
                rec["three"], rec["inside"] = float(g.group(1)), float(g.group(2))
                rec["load"] = list(map(float, g.group(3).split()))
        rows[cur][m.group(1)].append(rec)
print("joint order per leg: hip thigh calf; FL = first three. sat = share at >= 98 % of limit, use = mean |tau|/limit")
for (p, g), r in sorted(rows.items()):
    print(f"{p:10s} {g:18s} n={len(r['out'])}  {' '.join(r['out'])}")
    for w in ("STEADY", "LAST"):
        recs = [x for x in r[w] if len(x["su"]) == 12]
        if not recs:
            continue
        su = np.array([x["su"] for x in recs])                      # runs x 12 x 2
        fl = " ".join(f"{n} {su[:, k, 0].mean():.2f}/{su[:, k, 1].mean():.2f}" for k, n in enumerate(("hip", "thigh", "calf")))
        other = su[:, 3:, 0].max(axis=1).mean()
        sup = [x for x in recs if "three" in x]
        s = ""
        if sup:
            ld = np.mean([x["load"] for x in sup], axis=0)
            s = (f" | >=3 wheels {np.mean([x['three'] for x in sup]):.2f} COM inside {np.mean([x['inside'] for x in sup]):.2f}"
                 f" | wheels down FL {ld[0]:.2f} FR {ld[1]:.2f} RL {ld[2]:.2f} RR {ld[3]:.2f}")
        print(f"   {w:6s} FL {fl} | other legs max sat {other:.2f}{s}")
