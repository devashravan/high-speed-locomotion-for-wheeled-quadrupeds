"""Compact view of tools/v1_verify.txt (over95_table.py output): per condition and command, e6 @2000 next to d2g @1528:
body speed, time share >= 95 % / >= 98.5 % for wheel / knee / thigh, longest >= 98.5 % burst, wheel speed max.
Usage: v1_table.py [v1_verify.txt]"""
import re
import sys

f = sys.argv[1] if len(sys.argv) > 1 else "v1_verify.txt"
d = {}
lab = part = None
for ln in open(f, errors="replace"):
    m = re.match(r"== v1_(\w+?)_(flat|uneven|stairs|pay10un|pay10)\s+\((.*)\)", ln)
    if m:
        lab, cond = m.group(1), m.group(2)
        part = "launch" if "transient" in m.group(3) else "steady"
        continue
    m = re.search(r"vx\s+([\d.]+) \(body\s+(-?[\d.]+)\) (\w+)\s.*DUTY>=95\s+([\d.]+) %\s+DUTY>=98.5\s+([\d.]+) %\s+burst\s+(\d+) ms"
                  r"\s+tau rms\s+([\d.]+)\s+\|dq\|max\s+([\d.]+)(.*)", ln)
    if m and lab:
        vx, body, joint = float(m.group(1)), float(m.group(2)), m.group(3)
        d.setdefault((cond, part, vx), {}).setdefault(lab, {})[joint] = (
            float(m.group(4)), float(m.group(5)), int(m.group(6)), float(m.group(7)), float(m.group(8)), body,
            "FELL" in m.group(9))
order = {"flat": 0, "pay10": 1, "uneven": 2, "pay10un": 3, "stairs": 4}
print("condition part    cmd | policy    body | >=95 % wheel knee thigh | >=98.5 % wheel knee thigh | burst ms wheel knee thigh |"
      " wheel max | rms knee thigh")
for (cond, part, vx) in sorted(d, key=lambda k: (order[k[0]], k[1] != "steady", k[2])):
    for lab in sorted(d[(cond, part, vx)], reverse=True):
        j = d[(cond, part, vx)][lab]
        w, k, t = j["wheel"], j["calf"], j["thigh"]
        print(f"{cond:8s} {part:6s} {vx:4.1f} | {lab:9s} {w[5]:5.2f} | {w[0]:5.1f} {k[0]:5.1f} {t[0]:5.1f} | "
              f"{w[1]:5.1f} {k[1]:5.1f} {t[1]:5.1f} | {w[2]:4d} {k[2]:4d} {t[2]:4d} | {w[4]:5.1f} | {k[3]:5.1f} {t[3]:5.1f}"
              f"{'  FELL' if w[6] else ''}")
