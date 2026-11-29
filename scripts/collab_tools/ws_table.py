"""One line per wrapper variant from a wsearch batch: dash peak / held at 0 and 30 ms, wheel-centre gaps, dash posture
(tracks, fore-aft), and from the team lead's eval at commands 6 / 7 the worst-leg share of requested torque >= 95 % per joint
type, the longest >= 98 % run and the wheel speed maximum. Usage: ws_table.py <ws_batch.txt> <ws_batch_over95.txt>"""
import re
import sys

dash, post, lim, duty = {}, {}, {}, {}
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"delay\s+(\d+) ms (\S+)\s+\| peak mean ([\d.]+).*?held ([\d.]+).*?wheel gap min ([\d.]+).*?fell/self/body (\S+)", line)
    if m:
        dash.setdefault(m.group(2), {})[int(m.group(1))] = (float(m.group(3)), float(m.group(4)), float(m.group(5)), m.group(6))
        continue
    if line.startswith("F__lat0"):
        p = [c.strip() for c in line.split("|")]
        post[p[0].split()[1]] = (p[7], p[8], p[6], p[4])          # fore-aft, tracks, wheel offsets, pitch
lab = None
try:
    for line in open(sys.argv[2], errors="replace"):
        if line.startswith("=="):
            lab = line.split()[1]
            continue
        m = re.match(r"\s+vx\s+([\d.]+) \(body ([\d.]+)\) (\w+)\s.*?REQUESTED>=95\s+([\d.]+) %.*?longest\s+(\d+) ms.*?\|dq\|max\s+([\d.]+)", line)
        if m and lab:
            lim.setdefault(lab, {})[(float(m.group(1)), m.group(3))] = (float(m.group(4)), int(m.group(5)), float(m.group(6)),
                                                                         float(m.group(2)))
            d = re.search(r"DUTY>=95\s+([\d.]+) %\s+DUTY>=98.5\s+([\d.]+) %\s+burst\s+(\d+) ms\s+tau rms\s+([\d.]+)", line)
            if d:
                duty.setdefault(lab, {})[(float(m.group(1)), m.group(3))] = tuple(float(v) for v in d.groups())
except FileNotFoundError:
    pass
print("label          | peak 0 / 30 ms | held 0 / 30 | gap 0 / 30 mm | falls 0 / 30 | fore-aft med/p5 | tracks F R | "
      "cmd 7: body | req>=95 % wheel knee thigh | longest>=98 ms wheel knee | wheel max rad/s || cmd 6: wheel knee thigh")
for L, d in dash.items():
    a, b = d.get(0), d.get(30)
    if not a or not b:
        continue
    s = f"{L:14s} | {a[0]:.3f} / {b[0]:.3f}  | {a[1]:.2f} / {b[1]:.2f} | {a[2]:5.1f} / {b[2]:5.1f} | {a[3]:>5s} / {b[3]:<5s} | "
    p = post.get(L)
    s += f"{p[0]:>13s} | {p[1]:>9s} | " if p else f"{'-':>13s} | {'-':>9s} | "
    q = lim.get(L, {})
    if (7.0, "wheel") in q:
        w, k, t = q[(7.0, "wheel")], q.get((7.0, "calf"), (0, 0, 0, 0)), q.get((7.0, "thigh"), (0, 0, 0, 0))
        s += f"{w[3]:.2f} | {w[0]:5.1f} {k[0]:5.1f} {t[0]:5.1f} | {w[1]:4d} {k[1]:4d} | {w[2]:.1f} || "
        if (6.0, "wheel") in q:
            s += f"{q[(6.0, 'wheel')][0]:5.1f} {q.get((6.0, 'calf'), (0,))[0]:5.1f} {q.get((6.0, 'thigh'), (0,))[0]:5.1f}"
    print(s)
    dd = duty.get(L, {})
    if (7.0, "wheel") in dd:      # true physics-rate time share (Codex 158): >= 95 %, >= 98.5 %, longest burst, torque RMS
        f = lambda k: " / ".join(f"{v:.1f}" for v in dd.get(k, (0, 0, 0, 0)))  # noqa: E731
        print(f"{'':14s} |   duty cmd 7 (>=95 % / >=98.5 % / burst ms / rms N m): wheel {f((7.0, 'wheel'))} | knee {f((7.0, 'calf'))} "
              f"| thigh {f((7.0, 'thigh'))} || cmd 6 knee {f((6.0, 'calf'))} wheel {f((6.0, 'wheel'))}")
