"""Count battery passes per label from summary_qk_<tag>_<label>_n*.csv, EXCLUDING bars / step / mixed (team lead's
rule): E bars_10cm, E step_10cm, E mixed, H stack_bars. Usage: python qual_count.py <dir> <tag> <label> [...]"""
import csv, glob, os, sys
from collections import defaultdict

d, tag, labels = sys.argv[1], sys.argv[2], sys.argv[3:]
EXCL = {("E", "bars_10cm"), ("E", "step_10cm"), ("E", "mixed"), ("H", "stack_bars")}
for l in labels:
    tot = ok = 0
    grp = defaultdict(lambda: [0, 0])
    fails = defaultdict(int)
    for f in sorted(glob.glob(os.path.join(d, f"summary_qk_{tag}_{l}_n*.csv"))):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            g, c = r.get("group") or r.get("Group"), r.get("case") or r.get("name")
            if (g, c) in EXCL:
                continue
            p = (r.get("result") or r.get("status") or "").upper().startswith("PASS")
            tot += 1; ok += p; grp[g][0] += p; grp[g][1] += 1
            if not p:
                fails[f"{g}:{c}"] += 1
    print(f"{l:10s} {ok}/{tot}  " + " ".join(f"{g} {a}/{b}" for g, (a, b) in sorted(grp.items())))
    print("           fails:", dict(sorted(fails.items())))
