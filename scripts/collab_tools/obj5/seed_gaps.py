"""Per-seed whole-run minimum gap and time for one cell / W of a zero5 file. Usage: python seed_gaps.py label cell W"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
a, cell, W = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = sorted([r for r in json.load(open(os.path.join(H, f"zero5_{a}.json"))) if "err" not in r and r["cell"] == cell and r["W"] == W],
           key=lambda r: r["seed"])
for r in R:
    print(f"  seed {r['seed']:2d} gap {r['gap']:6.1f} time {r.get('time', float('nan')):6.2f} peak {r['peak']:.3f} selfc {r['selfc']}")
