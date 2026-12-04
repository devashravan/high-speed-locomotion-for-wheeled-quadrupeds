"""Proportional shake rule screen: rt3s35 (kq 0) vs rt3q05 (kq 0.5) vs rt3q10 (kq 1.0), paired seeds 0-11; m34 / m26 for
reference. blocks10 / dash0 at W35 / 34 / 33; rough / slopes / payload-rough at W34."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(*labels):
    out = []
    for a in labels:
        p = os.path.join(H, f"zero5_{a}.json")
        if os.path.exists(p):
            out += [r for r in json.load(open(p)) if "err" not in r]
    return out
ARMS = {"m26": ("m26_6000", "sv_m26", "pl_m26"), "m34": ("m34_6399", "sv_m34", "pl_m34"),
        "rt3s35 kq0": ("sl_rt3s35", "pl_rt3s35"), "rt3q05 kq0.5": ("qa_rt3q05", "qb_rt3q05"),
        "rt3q10 kq1.0": ("qa_rt3q10", "qb_rt3q10")}
def cell(R, c, W):
    rr = [r for r in R if r["cell"] == c and r["W"] == W]
    if not rr:
        return "-"
    fails = sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
    if c.startswith("slope"):
        return f"up {np.nanmean([r.get('up', np.nan) for r in rr]):.2f} f{fails}"
    return f"v {np.nanmean([r['v_mean'] for r in rr]):.2f} t {np.nanmean([r['time'] for r in rr]):4.1f} f{fails} g{min(r['gap'] for r in rr):.0f}"
for c, Ws in (("blocks10", (35, 34, 33)), ("dash0", (35, 34, 33)), ("un2c7", (34,)), ("un4c7", (34,)), ("un6c7", (34,)),
              ("blk5c7", (34,)), ("slope15", (35, 34, 33)), ("slope25", (35, 34, 33)), ("pl10u4", (34,))):
    print(f"== {c}")
    for name, labels in ARMS.items():
        R = load(*labels)
        print(f"  {name:13s} " + " | ".join(f"W{W}: {cell(R, c, W):28s}" for W in Ws))
