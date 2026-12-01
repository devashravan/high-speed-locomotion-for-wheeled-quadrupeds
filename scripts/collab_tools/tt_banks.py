"""Laptop (30 Nov): two banks of 36 dash seeds side by side for m3 @2380, m5 @2420 (bank 1 only) and the four veto
teachers of chain108. Reads the "delay" lines of d1_meas.py:
  bank 1 (noise seeds 0-35): pa_dash.txt (m3), ps_m5g_2420.txt (m5), ps_tt.txt (teachers)
  bank 2 (noise seeds 36-71): ps_tt2.txt (m3 and the teachers)
Prints per model and delay: peak, 100 m, worst / three lowest / median wheel distance and the self-contact count per
bank and pooled over 72 seeds, and Fisher's exact test of the pooled delayed-contact count against m3's."""
import math
import re
import sys

import numpy as np

SRC = {1: {"m3": ("pa_dash.txt", "pa_m3"), "m5": ("ps_m5g_2420.txt", "ps_s"), "tl": ("ps_tt.txt", "ps_tl"),
           "t05": ("ps_tt.txt", "ps_t05"), "t10": ("ps_tt.txt", "ps_t10"), "t15": ("ps_tt.txt", "ps_t15")},
       2: {"m3": ("ps_tt2.txt", "m3s36"), "tl": ("ps_tt2.txt", "ps_tl"), "t05": ("ps_tt2.txt", "ps_t05"),
           "t10": ("ps_tt2.txt", "ps_t10"), "t15": ("ps_tt2.txt", "ps_t15")}}
PAT = re.compile(r"^delay\s+(\d+) ms (\S+)\s+\| peak mean ([\d.]+) min ([\d.]+) max ([\d.]+);.*?\| held ([\d.]+) \| 100 m ([\d.]+) s \| "
                 r"wheel gap min ([\d.]+) mm \(per seed ([\d ]+)\).*?fell/self/body (\d+)/(\d+)/(\d+)")


def read(fn, lab):
    out = {}
    try:
        for ln in open(fn, encoding="utf-8", errors="replace"):
            m = PAT.match(ln)
            if m and m.group(2) == lab:
                out[int(m.group(1))] = dict(peak=float(m.group(3)), held=float(m.group(6)), time=float(m.group(7)), gmin=float(m.group(8)),
                                            gaps=[int(v) for v in m.group(9).split()], fell=int(m.group(10)), selfc=int(m.group(11)),
                                            body=int(m.group(12)))
    except FileNotFoundError:
        pass
    return out


def fisher(a, b, c, d):
    """two-sided Fisher exact p for the table [[a, b], [c, d]]"""
    n = a + b + c + d
    p0 = math.comb(a + b, a) * math.comb(c + d, c) / math.comb(n, a + c)
    tot = 0.0
    for x in range(0, min(a + b, a + c) + 1):
        y = a + c - x
        if y < 0 or y > c + d:
            continue
        p = math.comb(a + b, x) * math.comb(c + d, y) / math.comb(n, a + c)
        if p <= p0 * (1 + 1e-9):
            tot += p
    return tot


D = {b: {k: read(*v) for k, v in s.items()} for b, s in SRC.items()}
for lat in (0, 30):
    print(f"\n==== delay {lat} ms: per bank (36 noise seeds each) and pooled")
    print("model | bank | peak  | 100 m s | wheel distance: worst (exact), three lowest, median mm | self-contacts | falls")
    for k in ("m3", "m5", "tl", "t05", "t10", "t15"):
        rows = [(b, D[b][k][lat]) for b in (1, 2) if k in D[b] and lat in D[b][k]]
        for b, r in rows:
            g = sorted(r["gaps"])
            print(f"{k:5s} |  {b}   | {r['peak']:.3f} | {r['time']:6.2f}  | {r['gmin']:6.1f}, {g[:3]}, {np.median(g):.1f} | {r['selfc']} of {len(g)} | {r['fell']}")
        if len(rows) == 2:
            g = sorted(rows[0][1]["gaps"] + rows[1][1]["gaps"])
            sc = sum(r["selfc"] for _, r in rows)
            line = (f"{k:5s} | 1+2  | {np.mean([r['peak'] for _, r in rows]):.3f} | {np.mean([r['time'] for _, r in rows]):6.2f}  | "
                    f"{min(r['gmin'] for _, r in rows):6.1f}, {g[:3]}, {np.median(g):.1f} | {sc} of {len(g)} | {sum(r['fell'] for _, r in rows)}")
            if k != "m3" and lat in D[1]["m3"] and lat in D[2].get("m3", {}):
                m3c = D[1]["m3"][lat]["selfc"] + D[2]["m3"][lat]["selfc"]
                line += f" | Fisher p against m3's {m3c} of 72: {fisher(sc, len(g) - sc, m3c, 72 - m3c):.2f}"
                # seeds below m3's worst of the same bank(s)
                m3w = min(D[1]["m3"][lat]["gmin"], D[2]["m3"][lat]["gmin"])
                line += f" | worst against m3's worst of 72 ({m3w:.1f}): {min(r['gmin'] for _, r in rows) - m3w:+.1f} mm"
            print(line)
if len(sys.argv) > 1 and sys.argv[1] == "seeds":
    for b in (1, 2):
        for k, v in D[b].items():
            for lat, r in v.items():
                print(b, k, lat, " ".join(str(x) for x in r["gaps"]))
