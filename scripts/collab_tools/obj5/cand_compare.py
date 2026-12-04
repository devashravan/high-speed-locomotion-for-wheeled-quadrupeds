"""Side-by-side of the clean-checkpoint candidates on the 12-seed gate battery (W34 unless noted)."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(l):
    p = os.path.join(H, f"zero5_{l}.json")
    return [r for r in json.load(open(p)) if "err" not in r] if os.path.exists(p) else []
C = sys.argv[1:] or ["m35_6698x", "m36a_6996", "m36b_6997"]
D = {c: load(c) for c in C}
def v(R, cell, W, key):
    rr = [r for r in R if r["cell"] == cell and r["W"] == W]
    if not rr:
        return "-"
    if key == "time":
        return f"{np.mean([r['time'] for r in rr]):.2f}"
    if key == "up":
        return f"{np.nanmean([r.get('up', np.nan) for r in rr]):.2f}"
    ok = [r for r in rr if r["ok"]]
    return f"{np.mean([r['v_mean'] for r in rr]):.2f}/f{len(rr) - len(ok)}"
rows = [("100 m W35 (s)", "dash0", 35, "time"), ("100 m W34 (s)", "dash0", 34, "time"), ("100 m W33 (s)", "dash0", 33, "time"),
        ("100 m W28 (s)", "dash0", 28, "time"), ("20 ms dash", "dash20", 34, "v"), ("slope15 W34", "slope15", 34, "up"),
        ("slope25 W34", "slope25", 34, "up"), ("uneven 2 cm c7", "un2c7", 34, "v"), ("uneven 4 cm c7", "un4c7", 34, "v"),
        ("uneven 6 cm c7", "un6c7", 34, "v"), ("uneven 8 cm c7", "un8c7", 34, "v"), ("uneven 4 cm c5", "un4c5", 34, "v"),
        ("blocks 5 cm c7", "blk5c7", 34, "v"), ("blocks 5 cm c5", "blk5c5", 34, "v"), ("blocks 10 cm c4", "blk10c4", 34, "v"),
        ("10 kg flat", "pl10", 34, "v"), ("10 kg fwd", "pl10f", 34, "v"), ("10 kg side", "pl10s", 34, "v"),
        ("10 kg on 4 cm", "pl10u4", 34, "v"), ("turn", "turn", 34, "v"), ("cmd 4", "cmd4", 34, "v"), ("cmd 6", "cmd6", 34, "v")]
print(f"{'':16s}" + "".join(f"{c:>14s}" for c in C))
for name, cell, W, key in rows:
    print(f"{name:16s}" + "".join(f"{v(D[c], cell, W, key):>14s}" for c in C))
