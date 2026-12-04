"""Seeds with self-contact per cell / W in the fold-delay sweep files."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
for a in ("fdm26", "fdx6"):
    R = [r for r in json.load(open(os.path.join(H, f"zero5_{a}.json"))) if "err" not in r and r["selfc"]]
    print(a, sorted((r["cell"], r["W"], r["seed"]) for r in R))
