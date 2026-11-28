"""Summarise turn_teacher_eval.py output (summary.json): per policy, attainment per command type and size, both signs
averaged, falls / self-contacts / drift flagged. Usage: turn_summary.py <dir>/summary.json"""
import json
import sys

rows = json.load(open(sys.argv[1]))
by = {}
for r in rows:
    if "error" in r:
        continue
    c = r["cmd"]
    kind = "yaw " if (c[2] and not c[0]) else ("roll" if c[2] else "lat ")
    by.setdefault((r["label"], kind, abs(c[0]), abs(c[1]), abs(c[2])), []).append(r)
cur = None
for (lab, kind, vx, vy, wz), rs in sorted(by.items()):
    if lab != cur:
        print(lab)
        cur = lab
    att = 100 * sum(x["att"] for x in rs) / len(rs)
    flags = (" FELL" if any(x["fell"] for x in rs) else "") + (" SELF" if any(x["self_contacts"] > 0 for x in rs) else "")
    drift = "" if rs[0]["drift"] is None else " drift %.2f m" % (sum(x["drift"] for x in rs) / len(rs))
    print(f"   {kind} vx {vx:.1f} vy {vy:.1f} wz {wz:.1f}: {att:6.1f} %{flags}{drift}")
