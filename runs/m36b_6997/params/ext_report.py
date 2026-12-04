"""Clean-checkpoint decision on 36 seeds per W (0-11 from the gate battery + 12-35 from the extended screen):
blocks10 falls / self-contacts / unfinished and clean mean speed per W; push wheel gap per W (minimum and 5th percentile)
and push failures. Usage: python ext_report.py name=battery_label:ext_label ..."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(lab):
    p = os.path.join(H, f"zero5_{lab}.json")
    return [r for r in json.load(open(p)) if "err" not in r] if os.path.exists(p) else []
print(f"{'':12s} | blocks10 fails sc/fell/unf (of n) and clean mean, W35 / W34 / W33        | push gap min / p5 (fails), W34 / W33")
for arg in sys.argv[1:]:
    name, labs = arg.split("=")
    R = []
    for lab in labs.split(":"):
        R += load(lab)
    seen, RR = set(), []
    for r in R:
        k = (r["cell"], r["W"], r["seed"])
        if k not in seen:
            seen.add(k); RR.append(r)
    out, tot, n_tot = [], 0, 0
    for W in (35, 34, 33):
        rr = [r for r in RR if r["cell"] == "blocks10" and r["W"] == W]
        sc = sum(r["selfc"] for r in rr); fe = sum(r["fell"] and not r["selfc"] for r in rr)
        un = sum((not r["ok"]) and not r["selfc"] and not r["fell"] for r in rr)
        ok = [100.0 / r["time"] for r in rr if r["ok"]]
        tot += sc + fe + un; n_tot += len(rr)
        out.append(f"{sc}/{fe}/{un} of {len(rr)} {np.mean(ok) if ok else float('nan'):.2f}")
    po = []
    for W in (34, 33):
        rr = [r for r in RR if r["cell"] == "push" and r["W"] == W]
        g = [r["gap"] for r in rr]
        f = sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
        po.append(f"{min(g) if g else float('nan'):.0f} / {np.percentile(g, 5) if g else float('nan'):.0f} ({f}/{len(rr)})")
    print(f"{name:12s} | {' | '.join(out)}  total {tot}/{n_tot} | {' | '.join(po)}")
