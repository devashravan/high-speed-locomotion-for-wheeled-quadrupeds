"""Codex 254 pre-launch screens (12 seeds, W34 unless named): per label and cell: fails (selfc / fell / unfinished),
mean v_mean, mean time, min gap; also the severity sweep of m26 / m34 / X6 for comparison."""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(a):
    p = os.path.join(H, f"zero5_{a}.json")
    return [r for r in json.load(open(p)) if "err" not in r] if os.path.exists(p) else []
def line(a, cells, W=34):
    R = load(a)
    out = []
    for c in cells:
        rr = [r for r in R if r["cell"] == c and r["W"] == W]
        if not rr:
            out.append(f"{c}: -"); continue
        sc = sum(r["selfc"] for r in rr); fe = sum(r["fell"] and not r["selfc"] for r in rr)
        un = sum((not r["ok"]) and not r["selfc"] and not r["fell"] for r in rr)
        out.append(f"{c}: n{len(rr)} v {np.nanmean([r['v_mean'] for r in rr]):.2f} t {np.nanmean([r['time'] for r in rr]):5.1f} "
                   f"fail {sc}sc/{fe}f/{un}u gap {min(r['gap'] for r in rr):.0f}")
    print(f"  {a:12s} W{W} | " + " | ".join(out))
print("== severity sweep (command 7, W34): uneven 2 / 4 / 6 cm (60 m), blocks 5 cm (100 m)")
for a in ("sv_m26", "sv_m34", "sv_x6", "pl_rt3s35"):
    line(a, ["un2c7", "un4c7", "un6c7", "blk5c7"])
print("== payload 10 kg (W34): centred flat, forward-shifted, side-shifted, centred on 4 cm uneven")
for a in ("pl_m26", "pl_m34", "pl_rt3s35"):
    line(a, ["pl10", "pl10f", "pl10s", "pl10u4"])
print("== dash20 W34 / dash0 W28")
for a in ("m34_6399", "pl_rt3s35"):
    line(a, ["dash20"])
for a in ("m34_6399", "pl28_rt3s35"):
    line(a, ["dash0"], 28)
