"""One line per posture-wrapper variant of a psearch batch (speed/ps_<batch>.txt): mean peak of 12 seeds at 0 / 30 ms,
wheel gaps, falls, then the dash posture (launch dip, running pitch + = nose down, front / rear wheel vs hip, same-side
spacing median / p5, tracks, hips) and from the team lead's eval at command 7 the time share >= 95 % of the limit for wheel /
knee / thigh and the wheel speed maximum. Usage: ps_table.py <ps_batch.txt> [...]"""
import re
import sys

print("label        | peak 0 / 30   | gap 0 / 30    | falls 0 / 30  | dip  pitch | F / R wheel | spacing med/p5 | tracks F R | "
      "hips F R    | duty w / k / t   | wheel max")
for fn in sys.argv[1:]:
    dash, post, duty = {}, {}, {}
    lab = None
    for line in open(fn, errors="replace"):
        m = re.match(r"delay\s+(\d+) ms (\S+)\s+\| peak mean ([\d.]+).*?wheel gap min ([\d.]+).*?fell/self/body (\S+)", line)
        if m:
            dash.setdefault(m.group(2), {})[int(m.group(1))] = (float(m.group(3)), float(m.group(4)), m.group(5))
            continue
        if line.startswith("F__lat0"):
            p = [c.strip() for c in line.split("|")]
            post[p[0].split()[1]] = p
            continue
        if line.startswith("=="):
            lab = line.split()[1]
            continue
        m = re.match(r"\s+vx\s+7.0 \(body ([\d.]+)\) (\w+)\s.*DUTY>=95\s+([\d.]+) %.*\|dq\|max\s+([\d.]+)", line)
        if m and lab:
            duty.setdefault(lab, {})[m.group(2)] = (float(m.group(3)), float(m.group(4)))
    for L, d in dash.items():
        a, b = d.get(0, (0, 0, "-")), d.get(30, (0, 0, "-"))
        p, q = post.get(L), duty.get(L, {})
        s = f"{L:12s} | {a[0]:.3f} / {b[0]:.3f} | {a[1]:5.1f} / {b[1]:5.1f} | {a[2]:>6s} / {b[2]:<6s} | "
        s += (f"{p[3]:>4s} {p[4]:>5s} | {p[6]:>11s} | {p[7]:>14s} | {p[8]:>10s} | {p[9]:>11s} | " if p else "- | - | - | - | - | ")
        if q:
            s += (f"{q.get('wheel', (0, 0))[0]:4.1f} / {q.get('calf', (0, 0))[0]:4.1f} / {q.get('thigh', (0, 0))[0]:4.1f} | "
                  f"{q.get('wheel', (0, 0))[1]:.1f}")
        print(s)
