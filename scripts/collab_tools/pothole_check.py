"""Do forward-high falls on the evaluator's uneven deck start at a pothole? For each case dir: the track scene from its log,
pothole rows (deck pieces lower than the full deck = pothole floors) with their x / y extent, and the base x and y at the tip
(final crossing of |pitch| = 20 deg). Front wheels sit ~0.25-0.35 m ahead of the base at stance.
Usage: pothole_check.py <case dir> [...]"""
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

XML_DIR = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls")
for d in sys.argv[1:]:
    log = open(d + ".log").read() if os.path.exists(d + ".log") else ""
    m = re.search(r"track (scene_track_\w+\.xml)", log)
    if not m:
        print(d, "no scene in log")
        continue
    root = ET.parse(os.path.join(XML_DIR, m.group(1))).getroot()
    decks = []
    for g in root.iter("geom"):
        n = g.get("name", "")
        if re.match(r"uneven\d+_deck_\d+", n):
            px, py, pz = (float(v) for v in g.get("pos").split())
            sx, sy, sz = (float(v) for v in g.get("size").split())
            decks.append((px - sx, px + sx, py - sy, py + sy, 2 * sz))
    full = max(t for *_, t in decks)
    holes = [(xa, xb, ya, yb, full - t) for xa, xb, ya, yb, t in decks if t < full - 1e-6]
    z = np.load(os.path.join(d, "timeseries.npz"))
    met = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    pitch = np.degrees(z["pitch"])
    ok = np.flatnonzero(np.abs(pitch) <= 20)
    i = min(int(ok[-1]) + 1, len(pitch) - 1) if ok.size else 0
    bx, by = float(z["px"][i]), float(z["py"][i])
    near = sorted(holes, key=lambda h: abs((h[0] + h[1]) / 2 - bx))[:3]
    print(f"{os.path.basename(d)} fell={met['fell']} tip base x {bx:.2f} y {by:+.2f}; nearest pothole floors (x0-x1, y0..y1, depth):",
          "; ".join(f"{a:.2f}-{b:.2f}, {c:+.2f}..{e:+.2f}, {dep*100:.0f} cm" for a, b, c, e, dep in near))
