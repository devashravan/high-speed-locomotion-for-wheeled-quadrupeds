"""Report on tools/pb_blocks.py runs (blocks course x payload cases): pass table per model and payload case, then
every failure grouped by kind with where / how fast / which bodies, and the patterns across failures.
Usage: python pb_report.py <runs.jsonl> [label ...] """
import collections
import json
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
labels = sys.argv[2:] or sorted({r["label"] for r in rows})
ORDER = ["none", "p0", "x+7", "x-7", "y+7", "y-7", "z+14", "corner", "xt"]
cases = [c for c in ORDER if any(r["case"] == c for r in rows)]
NOTE = {"none": "no payload", "p0": "10 kg centred", "x+7": "COM 7 cm forward", "x-7": "COM 7 cm back", "y+7": "COM 7 cm left", "y-7": "COM 7 cm right",
        "z+14": "COM 14 cm up", "corner": "COM 7 fwd, 7 left, 14 up", "xt": "10 kg at (5, 5, 10) cm"}


def pair_kind(p):
    if not p:
        return "-"
    k = max(p, key=p.get)
    a, b = [s.strip() for s in k.split("|")]
    la, lb = a[:2], b[:2]
    pa, pb = a.split("_")[1], b.split("_")[1]
    if la == lb:
        return f"same leg {la} ({pa}-{pb})"
    side = "same side" if la[1] == lb[1] else ("front pair" if la[0] == lb[0] == "F" else ("rear pair" if la[0] == lb[0] == "R" else "diagonal"))
    return f"{side} {la} {pa} - {lb} {pb}"


print(f"{len(rows)} runs; clean = finished 100 m with no fall and no self-contact")
print("\n== clean runs per payload case (of the runs done)")
print("payload case                    | " + " | ".join(f"{l:^22s}" for l in labels))
tot = {l: [0, 0] for l in labels}
for c in cases:
    cells = []
    for l in labels:
        rs = [r for r in rows if r["label"] == l and r["case"] == c and r.get("result") != "no result"]
        k = collections.Counter(r["result"] for r in rs)
        tot[l][0] += k["clean"]
        tot[l][1] += len(rs)
        cells.append(f"{k['clean']:2d}/{len(rs):2d} (self {k['self']:2d} fall {k['fall']:2d} stuck {k['stuck']:1d})" if rs else " " * 22)
    print(f"{c:7s} {NOTE[c]:23s} | " + " | ".join(cells))
print(f"{'all':31s} | " + " | ".join(f"{tot[l][0]:3d}/{tot[l][1]:3d} = {100 * tot[l][0] / max(tot[l][1], 1):4.1f} %          " for l in labels))

for l in labels:
    rs = [r for r in rows if r["label"] == l and r.get("result") not in ("no result", None)]
    if not rs:
        continue
    bad = [r for r in rs if r["result"] != "clean"]
    print(f"\n==================== {l}: {len(bad)} failures of {len(rs)} runs; mean speed of clean runs {np.mean([r['vmean'] for r in rs if r['result'] == 'clean'] or [0]):.2f} m/s, "
          f"mean 100 m time {np.mean([r['time100'] for r in rs if r['result'] == 'clean' and r.get('time100')] or [0]):.1f} s")
    # by terrain seed and noise seed
    print("   failures by block layout (terrain seed): " + ", ".join(f"{t}: {sum(1 for r in bad if r['ts'] == t)}/{sum(1 for r in rs if r['ts'] == t)}" for t in sorted({r['ts'] for r in rs})))
    print("   failures by noise seed: " + ", ".join(f"{n}: {sum(1 for r in bad if r['ns'] == n)}/{sum(1 for r in rs if r['ns'] == n)}" for n in sorted({r['ns'] for r in rs})))
    se = [r for r in rs if "selfev" in r]
    if se:
        v = np.array([r["selfev"]["v"] for r in se])
        x = np.array([r["selfev"]["x"] for r in se])
        print(f"   SELF-CONTACT in {len(se)} runs (incl. runs that later fell): speed at first contact median {np.median(v):.2f} m/s (10-90 %: {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}); "
              f"share above 3.6 m/s (running gait) {100 * (v > 3.6).mean():.0f} %, below 2 m/s {100 * (v < 2.0).mean():.0f} %; distance median {np.median(x):.0f} m, in the first 10 m {100 * (x < 10).mean():.0f} %")
        acc = np.array([r["selfev"]["v"] - r["selfev"]["v05"] for r in se])
        print(f"      speed change over the 0.5 s before: median {np.median(acc):+.2f} m/s; speeding up (> +0.2) {100 * (acc > 0.2).mean():.0f} %, slowing (< -0.2) {100 * (acc < -0.2).mean():.0f} %")
        kinds = collections.Counter(pair_kind(r.get("pairs")) for r in se)
        print("      bodies: " + "; ".join(f"{k} x{n}" for k, n in kinds.most_common(8)))
        rl = np.array([abs(r["selfev"]["roll"]) for r in se])
        print(f"      trunk at contact: |roll| median {np.median(rl):.0f} deg (> 10 deg in {100 * (rl > 10).mean():.0f} %), pitch median {np.median([r['selfev']['pitch'] for r in se]):+.0f} deg")
    fa = [r for r in rs if r["result"] == "fall"]
    if fa:
        print(f"   FALLS: {len(fa)}: causes " + ", ".join(f"{k} x{n}" for k, n in collections.Counter(r["cause"] for r in fa).most_common()))
        v1 = np.array([r["endev"]["v1"] for r in fa])
        x = np.array([r["endev"]["x"] for r in fa])
        print(f"      speed 1 s before the fall: median {np.median(v1):.2f} m/s (10-90 %: {np.percentile(v1, 10):.2f}-{np.percentile(v1, 90):.2f}); distance median {np.median(x):.0f} m; "
              f"preceded by a self-contact in {sum(1 for r in fa if 'selfev' in r)} of {len(fa)}")
        side = collections.Counter(("roll to the left" if r["endev"]["roll"] > 0 else "roll to the right") if r["cause"] == "roll" else ("nose down" if r["endev"]["pitch"] > 0 else "nose up") if r["cause"] == "pitch" else "belly / body hit" for r in fa)
        print("      direction: " + ", ".join(f"{k} x{n}" for k, n in side.most_common()))
    st = [r for r in rs if r["result"] == "stuck"]
    if st:
        print(f"   STUCK: {len(st)} at " + ", ".join(f"{r['endev']['x']:.0f} m" for r in st))
    print("   every failure:")
    for r in sorted(bad, key=lambda r: (ORDER.index(r["case"]), r["ts"], r["ns"])):
        s = f"     {r['case']:6s} layout {r['ts']} noise {r['ns']}: {r['result']:5s}"
        if "selfev" in r:
            e = r["selfev"]
            s += f" | self-contact at {e['x']:5.1f} m, {e['v']:.1f} m/s ({e['v'] - e['v05']:+.1f} in 0.5 s), roll {e['roll']:+.0f} pitch {e['pitch']:+.0f}, {pair_kind(r.get('pairs'))}"
        if "endev" in r:
            e = r["endev"]
            s += f" | {'fell' if r['result'] == 'fall' else 'stuck'} ({r['cause']}) at {e['x']:5.1f} m, {e['v1']:.1f} m/s 1 s before, roll {e['roll1']:+.0f} -> {e['roll']:+.0f}, pitch {e['pitch1']:+.0f} -> {e['pitch']:+.0f}"
        print(s)
print("PB_REPORT_DONE")
