"""Screens for the team lead's mean-speed targets (W34, seeds 0-11): blocks 10 cm at commands 3 / 4 / 5 / 7, uneven
2 / 4 / 6 / 8 cm, blocks 5 cm, slope 15, payload on 4 cm, flat dash. Per label: mean v (and fails / min gap)."""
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
ARMS = {"m26": ("m26_6000", "sv_m26", "pl_m26", "r8_m26"),
        "m34": ("m34_6399", "sv_m34", "pl_m34", "mc_m34", "bc_m34", "r8_m34"),
        "m35@6500": ("m35_6500", "bc_m35", "r8_m35"),
        "rt3q10": ("qa_rt3q10", "qb_rt3q10", "bc_rt3q10", "r8_rt3q10"),
        "rt3d10": ("da_rt3d10", "bc_rt3d10"), "rt3d15": ("da_rt3d15", "bc_rt3d15"), "rt3d20": ("da_rt3d20", "bc_rt3d20"),
        "rt3r075": ("rs_rt3r075",), "rt3r15": ("rs_rt3r15",), "rt3r25": ("rs_rt3r25",),
        "rt3r40": ("rs_rt3r40",), "rt3r60": ("rs_rt3r60",),
        "m35@6698": ("m35_6698",)}
CELLS = ["blk10c3", "blk10c4", "blk10c5", "blocks10", "un2c7", "un4c7", "un6c7", "un8c7", "blk5c7", "slope15", "pl10u4", "dash0"]
def cell(R, c):
    rr = [r for r in R if r["cell"] == c and r["W"] == 34]
    if not rr:
        return "-"
    f = sum(r["selfc"] or r["fell"] or not r["ok"] for r in rr)
    if c.startswith("slope"):
        return f"{np.nanmean([r.get('up', np.nan) for r in rr]):.2f}/f{f}"
    if c == "dash0":
        return f"{np.mean([r['time'] for r in rr]):.2f}s/f{f}"
    return f"{np.mean([r['v_mean'] for r in rr]):.2f}/f{f}"
print("W34 mean speed / fails of 12 (dash0 = 100 m time; slope15 = uphill speed)")
print(f"{'':10s}" + "".join(f"{c:>11s}" for c in CELLS))
for name, labels in ARMS.items():
    R = load(*labels)
    print(f"{name:10s}" + "".join(f"{cell(R, c):>11s}" for c in CELLS))
