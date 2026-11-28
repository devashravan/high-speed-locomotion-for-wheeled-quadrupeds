"""Self-contact pairs on the B3 test runs. Usage: b3_pairs.py <label> [...]"""
import glob
import json
import sys
from collections import Counter

for lab in sys.argv[1:]:
    for tag in ("unev_l20", "bars_l20"):
        tot, runs, first = Counter(), Counter(), []
        for p in sorted(glob.glob(f"speed/b3_ft/{lab}_{tag}_s*")):
            j = json.load(open(f"{p}/metrics.json"))
            for k, v in ((j.get("contacts") or {}).get("self_pairs") or {}).items():
                tot[k] += int(v); runs[k] += 1
            first.append(j["metrics"].get("self_collision_first_s"))
        print(f"=== {lab} {tag}: first contact (s) {first}")
        for k, v in tot.most_common(8):
            print(f"    {k:55s} {v:6d} samples in {runs[k]} runs")
