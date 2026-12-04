"""Paired comparison of zero5 labels against a base label on the same (W, cell, seed): mean diff of peak / 100 m time /
20 m time, failures, gap min. Usage: python sp2_report.py <base label> <label> [...]"""
import json, sys
import numpy as np
def load(l):
    return {(r["W"], r["cell"], r["seed"]): r for r in json.load(open(f"zero5_{l}.json"))}
base = load(sys.argv[1])
for lab in sys.argv[2:]:
    R = load(lab)
    print(f"== {lab} vs {sys.argv[1]}")
    for cell in ("dash0", "dash20"):
        for W in (34, 35, 33):
            ks = [k for k in R if k[0] == W and k[1] == cell and k in base]
            if not ks:
                continue
            d = lambda f: np.array([R[k][f] - base[k][f] for k in ks if R[k].get(f) is not None and base[k].get(f) is not None])
            fails = sum(1 for k in ks if R[k]["fell"] or R[k]["selfc"]); bf = sum(1 for k in ks if base[k]["fell"] or base[k]["selfc"])
            gm = min(R[k]["gap"] for k in ks); gb = min(base[k]["gap"] for k in ks)
            dp, dt, d20 = d("peak"), d("time"), d("t20")
            print(f"  {cell} W{W} n{len(ks)}: peak {np.mean([R[k]['peak'] for k in ks]):.3f} (d {dp.mean():+.3f}, + in {np.sum(dp > 0)}/{len(dp)})"
                  f" | 100 m d {dt.mean():+.3f} s | 20 m d {d20.mean():+.3f} s | fails {fails} (base {bf}) | gap min {gm:.0f} (base {gb:.0f})"
                  f" | leg_sat {np.mean([R[k]['leg_sat'] for k in ks]):.3f} (base {np.mean([base[k]['leg_sat'] for k in ks]):.3f})")
