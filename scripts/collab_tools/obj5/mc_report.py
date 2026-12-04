"""Mid-command mild-rough screen (W34, seeds 0-11): un4c4, un4c5 (uneven 4 cm, 60 m), blk5c5 (blocks 5 cm, 100 m)."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
for a in ("mc_m34", "mc_rt3s35", "mc_rt3q10"):
    p = os.path.join(H, f"zero5_{a}.json")
    R = [r for r in json.load(open(p)) if "err" not in r] if os.path.exists(p) else []
    out = []
    for c in ("un4c4", "un4c5", "blk5c5"):
        rr = [r for r in R if r["cell"] == c]
        if not rr:
            out.append(f"{c}: -"); continue
        f = sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
        out.append(f"{c}: n{len(rr)} v {np.mean([r['v_mean'] for r in rr]):.2f} t {np.mean([r['time'] for r in rr]):5.1f} "
                   f"f{f} gap {min(r['gap'] for r in rr):.0f}")
    print(f"  {a:10s} | " + " | ".join(out))
