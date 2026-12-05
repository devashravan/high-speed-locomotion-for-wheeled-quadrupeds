import json, collections
d = json.load(open(r"D:\inter iit\collab\obj5\zero5_qsL_m40_7100.json"))
c = collections.defaultdict(list)
for r in d:
    c[r["cell"]].append(r)
open(r"D:\inter iit\collab\obj5\day1\sum_z5.txt", "w").write("  ".join(
    "%s %d/%d v%.2f" % (k, sum(not r.get("ok") for r in v), len(v), sum(r.get("v_mean") or 0 for r in v) / len(v)) for k, v in sorted(c.items())))
