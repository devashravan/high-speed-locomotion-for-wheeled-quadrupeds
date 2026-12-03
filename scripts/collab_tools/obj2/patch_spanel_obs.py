"""spanel.py (3 Dec, after the failed qualification): obstacle cells (bars 10 cm, mixed chain, blocks 10 cm at max
speed, as in the team battery group E; course seed = noise seed = seed) and body-rate statistics in every run
(pitch / roll rate from the logged attitude: p50 / p99 over the run, and the max in the 0.4 s before the first
self-contact)."""
import os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spanel.py")
s = open(p, encoding="utf-8").read()
reps = [
    ('''CELL_ENV = {"slope15"''',
     '''CELLS.update({"bars10": DASH + ["--latency-ms", "0", "--terrain", "bars", "--terrain-height", "0.10"],
              "mixed": DASH + ["--latency-ms", "0", "--terrain", "uneven", "bars", "blocks", "step"],
              "blocks10": DASH + ["--latency-ms", "0", "--terrain", "blocks", "--terrain-height", "0.10"]})
OBS_CELLS = ("bars10", "mixed", "blocks10")
PANEL_CELLS = ("dash0", "dash20", "push", "brake", "uneven", "turn", "slope15", "slope25")
CELL_ENV = {"slope15"'''),
    ('''    if cell.startswith("dash") or cell == "push":''',
     '''    if cell.startswith("dash") or cell == "push" or cell in OBS_CELLS:'''),
    ('''    if cell in ("dash0", "dash20", "push", "uneven"):''',
     '''    pr = np.degrees(np.abs(np.gradient(z["pitch"], t))); rr = np.degrees(np.abs(np.gradient(z["roll"], t)))
    d.update(pr50=float(np.percentile(pr, 50)), pr99=float(np.percentile(pr, 99)), rr99=float(np.percentile(rr, 99)))
    sc = z["self_contacts"] > 0
    if sc.any():
        t0 = float(t[sc][0]); k = (t > t0 - 0.4) & (t <= t0)
        d.update(sc_t=t0, sc_pr=float(pr[k].max()), sc_rr=float(rr[k].max()), sc_x=float(z["px"][sc][0]))
    if cell in ("dash0", "dash20", "push", "uneven") or cell in OBS_CELLS:'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
