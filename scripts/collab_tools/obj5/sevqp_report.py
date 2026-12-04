"""Severity sweep + proportional quiet-ground screen (12 seeds, W34): per label and cell, fails (selfc / fell / unfinished),
mean v_mean, mean time, min gap; slope cells: uphill speed."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(a):
    p = os.path.join(H, f"zero5_{a}.json")
    return [r for r in json.load(open(p)) if "err" not in r] if os.path.exists(p) else []
def line(a, cells):
    R = load(a)
    out = []
    for c in cells:
        rr = [r for r in R if r["cell"] == c and r["W"] == 34]
        if not rr:
            out.append(f"{c}: -"); continue
        sc = sum(r["selfc"] for r in rr); fe = sum(r["fell"] and not r["selfc"] for r in rr)
        un = sum((not r["ok"]) and not r["selfc"] and not r["fell"] for r in rr)
        if c.startswith("slope"):
            out.append(f"{c}: up {np.nanmean([r.get('up', np.nan) for r in rr]):.2f}")
        else:
            out.append(f"{c}: v {np.nanmean([r['v_mean'] for r in rr]):.2f} t {np.nanmean([r['time'] for r in rr]):5.1f} "
                       f"fail {sc}sc/{fe}f/{un}u gap {min(r['gap'] for r in rr):.0f}")
    print(f"  {a:10s} | " + " | ".join(out))
print("== severity sweep (command 7, W34): uneven 2 / 4 / 6 cm (60 m), blocks 5 cm (100 m)")
for a in ("sv_m26", "sv_m34", "sv_x6"):
    line(a, ["un2c7", "un4c7", "un6c7", "blk5c7"])
print("== proportional quiet-ground screen (W34)")
for a in ("m34_6399", "qp_m34d", "qp_m34q", "qp_m34q2", "m26_6000", "qp_m26q"):
    line(a, ["blocks10", "blk5c7", "un4c7"])
for a in ("m34_6399", "qp_m34d", "qp_m34q", "qp_m34q2", "m26_6000", "qp_m26q"):
    line(a, ["slope15", "slope25", "dash0"])
